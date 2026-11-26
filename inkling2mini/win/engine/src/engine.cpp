// The GPU engine. One Vulkan compute queue, no descriptor sets: every kernel gets device addresses in its push
// constants. The whole forward pass for one token is recorded once into a command buffer; what changes per
// token (the token, its position, the log-position scale) is read by the kernels from a small step buffer, so
// a step is: write the step buffer, submit, wait, read the logits.
//
// Memory on this APU: heap 0 is 62.6 GiB of system memory (host-visible), heap 1 a 2 GiB carve-out, both the
// same LPDDR5X. Weights and KV live in heap 0; activations in heap 1's host-visible type, so --check can read
// them. No single allocation may exceed 2 GiB (the driver's limit), so weights go in 1 GiB chunks.
#include "engine.h"
#include "quant.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace ink {

namespace {

#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) fail(std::string("vulkan: ") + #x + " = " + std::to_string(int(r_))); } while (0)

struct Push {
    uint64_t a[12] = {};
    uint32_t u[8] = {};
    float f[8] = {};
};
static_assert(sizeof(Push) == 160);

std::string exe_dir() {
#ifdef _WIN32
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    std::string p(buf, n);
    return p.substr(0, p.find_last_of("\\/"));
#else
    return ".";
#endif
}

std::vector<uint32_t> read_spv(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    INK_CHECK(f.good(), "engine: cannot read shader " + path);
    const size_t n = size_t(f.tellg());
    std::vector<uint32_t> code(n / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char *>(code.data()), std::streamsize(n));
    return code;
}

// a weight on the GPU: quants (or f32 rows) and, for quantised types, the f16 scales
// prompt chunks: up to kChunk tokens a submit. SWA caches are rings of kRing rows, so that a chunk's own keys
// never overwrite ones its earliest query still needs (window + chunk - 1 positions are live at once).
constexpr int kChunk = 512;
constexpr int kRing = kWindow + kChunk;
// decode attention: key ranges a kv head (attn_split.comp), up to 8 x 256 workgroups (attn_merge takes <= 256)
constexpr int kAttnSplits = 256;
constexpr uint32_t kBatchFrom = 4;   // measured on mss1: 2 tokens 0.13 s batched / 0.08 s serial, 4: 0.16 / 0.17

struct GTensor {
    uint32_t type = 0;
    uint64_t q = 0, s = 0;
    uint64_t q_expert = 0, s_expert = 0;   // bytes per expert (3D tensors)
    uint64_t g = 0;                        // NVFP4: f32 global scale an expert
    bool f32_math = false;                 // prefill: the f32 FMA GEMM, not f16 matrix units (router, controllers)
};

// the kernels' format for a weight type (the FMT specialisation of gemv, gemm_cm and the pipeline suffix)
inline const char * fmt_name(uint32_t type) {
    switch (type) {
        case GGML_F32:    return "f32";
        case GGML_Q8_0:   return "q8_0";
        case GGML_IQ4_NL: return "iq4_nl";
        case GGML_BF16:   return "bf16";
        case INK_NVFP4:   return "nvfp4";
        case INK_MXFP8:   return "mxfp8";
        case INK_MXFP4:   return "mxfp4";
        default:          fail("engine: no kernel for weight type " + std::to_string(type));
    }
}

} // namespace

struct Engine::Impl {
    const Model & m;
    int max_ctx;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;    // the one being recorded
    VkCommandBuffer dcmd = VK_NULL_HANDLE;   // decode: one token
    VkCommandBuffer pcmd = VK_NULL_HANDLE;   // prefill: one chunk of up to kChunk tokens, the first segment
    // A chunk is a chain of segments, one a visit, each its own submit: a whole chunk at 100K positions runs past
    // Windows' 2 s GPU watchdog (TDR) in one submission.
    std::vector<VkCommandBuffer> psegs;
    bool recording_prefill = false;
    VkFence fence = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::map<std::string, VkPipeline> pipes;
    std::vector<VkShaderModule> modules;
    VkPhysicalDeviceMemoryProperties memprops{};

    struct Block {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint8_t * map = nullptr;
        uint64_t addr = 0;
        size_t size = 0, used = 0;
    };
    std::vector<Block> blocks;   // every allocation, freed at the end

    // arenas
    int arena_weights = -1, arena_act = -1, arena_kv = -1, arena_out = -1;
    struct Arena { uint32_t type; size_t chunk; std::vector<int> blocks; };
    std::vector<Arena> arenas;

    // model on the GPU
    GTensor tok_embd, tok_norm, output, output_norm, output_res_query;
    struct GLayer {
        GTensor wq, wk, wv, wo, wgate, wrel, wsink, q_clip, rel_clip, rel_bias, k_conv, v_conv, attn_post_conv,
            ffn_post_conv, attn_norm, q_inp_norm, k_inp_norm, v_inp_norm, k_conv_proj, v_conv_proj, attn_res_query,
            ffn_res_query, ffn_norm, gate_inp, exp_probs_b, gate_up_exps, down_exps, msg_query;
        std::array<GTensor, kCtrl> ctrl_down, ctrl_gain, ctrl_forget;
    };
    std::array<GLayer, kLayers> L;

    // state
    uint64_t step_addr = 0;
    uint8_t * step_map = nullptr;
    uint64_t conv_addr = 0;           // [visit slot][kConvChannels][3]
    size_t conv_bytes = 0;
    std::array<uint64_t, kVisits> kc{}, vc{};
    uint64_t scratch = 0;             // attention scores [24][max_ctx]
    uint64_t attn_part = 0;           // split attention partials [24][kAttnSplits][2 + 128]
    uint64_t logits_addr = 0;
    uint64_t pstep_addr = 0;
    uint8_t * pstep_map = nullptr;
    int arena_pp = -1;                 // prefill: values that live across layer visits ([kChunk][kEmbd] streams)
    uint64_t pscr_base = 0;            // prefill: one visit's scratch, rewound at every visit
    size_t pscr_cap = 0, pscr_used = 0;
    std::vector<uint64_t> p_louts, p_ids, p_router;   // per visit, kept for prefill_debug
    uint32_t p_last_n = 0;
    const float * logits_map = nullptr;
    int pos = 0;

    struct TraceEntry { std::string name; int visit; uint64_t addr; int n; bool is_uint; };
    std::vector<TraceEntry> traces;
    std::map<uint64_t, uint8_t *> act_host;   // act block addr -> host pointer

    // profiler: a timestamp at every barrier; a stage is named by the kernels dispatched since the last one
    bool profile = false;
    float ts_period = 1.0f;                  // ns a tick
    VkQueryPool qpool[2] = {};               // decode, prefill
    std::vector<std::string> stage_names[2];
    std::string pending;
    struct Stat { double ms = 0; long n = 0; };
    std::map<std::string, Stat> prof[2];
    double prof_total[2] = {};
    long prof_submits[2] = {};
    static constexpr uint32_t kMaxStamps = 8192;
    int cb_index() const { return recording_prefill ? 1 : 0; }

    void stamp() {
        if (!profile) return;
        const int c = cb_index();
        stage_names[c].push_back(pending);
        pending.clear();
        INK_CHECK(stage_names[c].size() < kMaxStamps, "engine: too many profiler stamps");
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool[c], uint32_t(stage_names[c].size()));
    }
    void stamp_begin() {
        if (!profile) return;
        const int c = cb_index();
        stage_names[c].clear();
        pending.clear();
        vkCmdResetQueryPool(cmd, qpool[c], 0, kMaxStamps);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool[c], 0);
    }
    void collect(int c) {
        if (!profile) return;
        const size_t n = stage_names[c].size() + 1;
        std::vector<uint64_t> t(n);
        VK(vkGetQueryPoolResults(dev, qpool[c], 0, uint32_t(n), n * 8, t.data(), 8,
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        for (size_t i = 1; i < n; ++i) {
            const double ms = double(t[i] - t[i - 1]) * ts_period * 1e-6;
            Stat & st = prof[c][stage_names[c][i - 1]];
            st.ms += ms;
            ++st.n;
        }
        prof_total[c] += double(t[n - 1] - t[0]) * ts_period * 1e-6;
        ++prof_submits[c];
    }
    void report() {
        const char * what[2] = {"decode (a token)", "prefill (a chunk)"};
        for (int c = 0; c < 2; ++c) {
            if (!prof_submits[c]) continue;
            std::vector<std::pair<std::string, Stat>> v(prof[c].begin(), prof[c].end());
            std::sort(v.begin(), v.end(), [](auto & a, auto & b) { return a.second.ms > b.second.ms; });
            const double per = prof_total[c] / prof_submits[c];
            std::fprintf(stderr, "profile, %s: %ld submits, %.2f ms each on the GPU\n", what[c], prof_submits[c], per);
            for (auto & [name, st] : v) {
                if (st.ms / prof_total[c] < 0.005) continue;
                std::fprintf(stderr, "  %6.1f%%  %8.3f ms  %5ld stages  %s\n", 100 * st.ms / prof_total[c],
                             st.ms / prof_submits[c], st.n / prof_submits[c], name.empty() ? "(none)" : name.c_str());
            }
        }
    }

    Impl(const Model & model, int ctx, bool prof_) : m(model), max_ctx(ctx), profile(prof_) {}

    // ---------------------------------------------------------------- Vulkan setup

    void init_device() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "inkling395";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(instance, &n, nullptr);
        INK_CHECK(n > 0, "engine: no Vulkan device");
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(instance, &n, devs.data());
        phys = devs[0];
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(phys, &props);
        std::fprintf(stderr, "engine: %s\n", props.deviceName);
        ts_period = props.limits.timestampPeriod;
        vkGetPhysicalDeviceMemoryProperties(phys, &memprops);

        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
        qfam = UINT32_MAX;
        for (uint32_t i = 0; i < nq; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
        INK_CHECK(qfam != UINT32_MAX, "engine: no compute queue");

        // cooperative matrices (the WMMA units): the prompt GEMMs need 16x16x16 f16 x f16 -> f32 at subgroup scope
        {
            auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            INK_CHECK(get, "engine: no VK_KHR_cooperative_matrix");
            uint32_t nc = 0;
            get(phys, &nc, nullptr);
            std::vector<VkCooperativeMatrixPropertiesKHR> cp(nc, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
            get(phys, &nc, cp.data());
            bool ok = false;
            for (const auto & c : cp) {
                if (getenv("INK_COOPMAT")) {
                    std::fprintf(stderr, "coopmat M%u N%u K%u A%d B%d C%d R%d scope %d\n", c.MSize, c.NSize, c.KSize,
                                 c.AType, c.BType, c.CType, c.ResultType, c.scope);
                }
                ok |= c.MSize == 16 && c.NSize == 16 && c.KSize == 16 && c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                      c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                      c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.scope == VK_SCOPE_SUBGROUP_KHR;
            }
            INK_CHECK(ok, "engine: no 16x16x16 f16 -> f32 cooperative matrix");
        }
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        fcm.cooperativeMatrix = VK_TRUE;
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        f13.pNext = &fcm;
        f13.subgroupSizeControl = VK_TRUE;
        f13.computeFullSubgroups = VK_TRUE;
        f13.synchronization2 = VK_TRUE;
        f13.maintenance4 = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        f12.pNext = &f13;
        f12.bufferDeviceAddress = VK_TRUE;
        f12.shaderInt8 = VK_TRUE;
        f12.shaderFloat16 = VK_TRUE;
        f12.storageBuffer8BitAccess = VK_TRUE;
        f12.scalarBlockLayout = VK_TRUE;
        f12.vulkanMemoryModel = VK_TRUE;
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        f11.pNext = &f12;
        f11.storageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f11;
        f2.features.shaderInt64 = VK_TRUE;
        f2.features.shaderInt16 = VK_TRUE;

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f2;
        const char * exts[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.queueFamilyIndex = qfam;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK(vkCreateCommandPool(dev, &pci, nullptr, &pool));
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 2;
        VkCommandBuffer cbs[2];
        VK(vkAllocateCommandBuffers(dev, &cai, cbs));
        dcmd = cbs[0];
        pcmd = cbs[1];
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK(vkCreateFence(dev, &fci, nullptr, &fence));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VK(vkCreatePipelineLayout(dev, &plci, nullptr, &layout));
        if (profile) {
            INK_CHECK(qf[qfam].timestampValidBits > 0, "engine: the compute queue has no timestamps");
            VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qp.queryCount = kMaxStamps;
            for (VkQueryPool & q : qpool) VK(vkCreateQueryPool(dev, &qp, nullptr, &q));
        }
    }

    void make_pipe(const std::string & name, const std::string & file, int fmt = -1, uint32_t subgroup = 0) {
        const std::vector<uint32_t> code = read_spv(exe_dir() + "/shaders/" + file + ".spv");
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size() * 4;
        smci.pCode = code.data();
        VkShaderModule mod;
        VK(vkCreateShaderModule(dev, &smci, nullptr, &mod));
        modules.push_back(mod);
        VkSpecializationMapEntry me{0, 0, 4};
        const uint32_t spec = uint32_t(fmt);
        VkSpecializationInfo si{1, &me, 4, &spec};
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.stage.pSpecializationInfo = fmt >= 0 ? &si : nullptr;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        if (subgroup) {
            rss.requiredSubgroupSize = subgroup;
            cpci.stage.pNext = &rss;
            cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        }
        cpci.layout = layout;
        VkPipeline p;
        VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p));
        pipes[name] = p;
    }

    void init_pipes() {
        make_pipe("gemv_f32", "gemv", 0);
        make_pipe("gemv_q8_0", "gemv", 1);
        make_pipe("gemv_iq4_nl", "gemv", 2);
        make_pipe("gemv_bf16", "gemv", 3);
        make_pipe("gemv_nvfp4", "gemv", 4);
        make_pipe("gemv_mxfp8", "gemv", 5);
        make_pipe("gemv_mxfp4", "gemv", 6);
        for (const char * n : {"ew", "rmsnorm", "headnorm", "conv", "kvstore", "attn_split", "attn_merge", "mix", "topk", "embed"}) make_pipe(n, n);
        make_pipe("gemm_f32", "gemm", 0);
        make_pipe("gemm_bf16_f32", "gemm", 3);
        make_pipe("gemm_q8_0", "gemm_cm", 1, 32);
        make_pipe("gemm_iq4_nl", "gemm_cm", 2, 32);
        make_pipe("gemm_bf16", "gemm_cm", 3, 32);
        make_pipe("gemm_nvfp4", "gemm_cm", 4, 32);
        make_pipe("gemm_mxfp8", "gemm_cm", 5, 32);
        make_pipe("gemm_mxfp4", "gemm_cm", 6, 32);
        for (const char * n : {"pattn", "prow", "pchunk"}) make_pipe(n, n);
    }

    // ---------------------------------------------------------------- memory

    uint32_t find_type(VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid, int heap = -1) {
        for (uint32_t i = 0; i < memprops.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags f = memprops.memoryTypes[i].propertyFlags;
            if ((f & want) == want && (f & avoid) == 0 && (heap < 0 || int(memprops.memoryTypes[i].heapIndex) == heap)) return i;
        }
        fail("engine: no memory type with the wanted properties");
    }

    int new_block(uint32_t type, size_t size) {
        Block b;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, b.buf, &req);
        INK_CHECK(req.memoryTypeBits & (1u << type), "engine: buffer cannot use the chosen memory type");
        VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &fi;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        VK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        VK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        void * p = nullptr;
        if (memprops.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            VK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &p));
        }
        b.map = static_cast<uint8_t *>(p);
        VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        ai.buffer = b.buf;
        b.addr = vkGetBufferDeviceAddress(dev, &ai);
        b.size = size;
        blocks.push_back(b);
        return int(blocks.size() - 1);
    }

    int new_arena(uint32_t type, size_t chunk) {
        arenas.push_back({type, chunk, {}});
        return int(arenas.size() - 1);
    }

    // bump-allocate from an arena; returns the device address and (if mapped) the host pointer
    uint64_t alloc(int arena, size_t size, uint8_t ** host = nullptr, size_t align = 256) {
        Arena & a = arenas[arena];
        size = (size + align - 1) / align * align;
        INK_CHECK(size <= a.chunk, "engine: allocation larger than its arena's chunk");
        if (a.blocks.empty() || blocks[a.blocks.back()].used + size > blocks[a.blocks.back()].size) {
            a.blocks.push_back(new_block(a.type, a.chunk));
        }
        Block & b = blocks[a.blocks.back()];
        const uint64_t addr = b.addr + b.used;
        if (host) *host = b.map ? b.map + b.used : nullptr;
        b.used += size;
        return addr;
    }

    // an activation of n floats, zeroed, readable from the host
    uint64_t act(int n) {
        uint8_t * host = nullptr;
        const uint64_t a = alloc(arena_act, size_t(n) * 4, &host);
        std::memset(host, 0, size_t(n) * 4);
        act_host[a] = host;
        return a;
    }

    // ---------------------------------------------------------------- weights

    // copy a tensor to the GPU; quantised tensors are split into contiguous quants and f16 scales
    GTensor upload(const W & w, ThreadPool & tp) {
        GTensor g;
        if (!w) return g;
        const GgufTensor & t = *w.t;
        g.type = t.type;
        const int64_t rows = t.ne[1] * t.ne[2] * t.ne[3];
        const int64_t per_expert = t.ne[1];
        if (t.type == GGML_F32 || t.type == GGML_BF16) {
            const size_t es = t.type == GGML_F32 ? 4 : 2;
            uint8_t * host;
            g.q = alloc(arena_weights, t.nbytes, &host);
            tp.parallel_for(rows, [&](int64_t r) {
                const size_t rb = size_t(t.ne[0]) * es;
                std::memcpy(host + size_t(r) * rb, t.data + size_t(r) * rb, rb);
            }, 256);
            g.q_expert = size_t(per_expert) * t.ne[0] * es;
            return g;
        }
        // blocks: Q8_0 / IQ4_NL have an f16 scale first, NVFP4 / MXFP8 / MXFP4 a one-byte scale (E4M3 / E8M0)
        const int64_t bel = t.type == INK_NVFP4 ? 16 : 32;
        const int64_t nb = t.ne[0] / bel;
        const size_t qblock = t.type == GGML_Q8_0 ? 32 : t.type == GGML_IQ4_NL ? 16 : t.type == INK_NVFP4 ? 8
                            : t.type == INK_MXFP4 ? 16 : 32;
        const size_t sb = (t.type == GGML_Q8_0 || t.type == GGML_IQ4_NL) ? 2 : 1;
        const size_t src_block = sb + qblock;
        const size_t qbytes = size_t(rows * nb) * qblock;
        const size_t sbytes = size_t(rows * nb) * sb;
        uint8_t * qh;
        uint8_t * sh;
        g.q = alloc(arena_weights, qbytes, &qh);
        g.s = alloc(arena_weights, sbytes, &sh);
        g.q_expert = size_t(per_expert * nb) * qblock;
        g.s_expert = size_t(per_expert * nb) * sb;
        const uint8_t * src = t.data;
        tp.parallel_for(rows, [&](int64_t r) {
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t * blk = src + size_t(r * nb + b) * src_block;
                std::memcpy(qh + size_t(r * nb + b) * qblock, blk + sb, qblock);
                std::memcpy(sh + size_t(r * nb + b) * sb, blk, sb);
            }
        }, 64);
        if (!t.gscale.empty()) {
            uint8_t * gh;
            g.g = alloc(arena_weights, t.gscale.size() * 4, &gh);
            std::memcpy(gh, t.gscale.data(), t.gscale.size() * 4);
        }
        return g;
    }

    void init_weights() {
        ThreadPool tp;
        const double t0 = now_s();
        auto up = [&](const W & w) { return upload(w, tp); };
        tok_embd = up(m.tok_embd);
        tok_norm = up(m.tok_norm);
        output = up(m.output);
        output_norm = up(m.output_norm);
        output_res_query = up(m.output_res_query);
        for (int il = 0; il < kLayers; ++il) {
            const Layer & s = m.layers[il];
            GLayer & d = L[il];
            d.wq = up(s.wq); d.wk = up(s.wk); d.wv = up(s.wv); d.wo = up(s.wo); d.wgate = up(s.wgate);
            d.wrel = up(s.wrel); d.wsink = up(s.wsink); d.q_clip = up(s.q_clip); d.rel_clip = up(s.rel_clip);
            d.rel_bias = up(s.rel_bias); d.k_conv = up(s.k_conv); d.v_conv = up(s.v_conv);
            d.attn_post_conv = up(s.attn_post_conv); d.ffn_post_conv = up(s.ffn_post_conv);
            d.attn_norm = up(s.attn_norm); d.q_inp_norm = up(s.q_inp_norm); d.k_inp_norm = up(s.k_inp_norm);
            d.v_inp_norm = up(s.v_inp_norm); d.k_conv_proj = up(s.k_conv_proj); d.v_conv_proj = up(s.v_conv_proj);
            d.attn_res_query = up(s.attn_res_query); d.ffn_res_query = up(s.ffn_res_query);
            d.ffn_norm = up(s.ffn_norm); d.gate_inp = up(s.gate_inp); d.exp_probs_b = up(s.exp_probs_b);
            d.gate_inp.f32_math = true;
            d.gate_up_exps = up(s.gate_up_exps); d.down_exps = up(s.down_exps); d.msg_query = up(s.msg_query);
            for (int c = 0; c < kCtrl; ++c) {
                d.ctrl_down[c] = up(s.ctrl_down[c]);
                d.ctrl_gain[c] = up(s.ctrl_gain[c]);
                d.ctrl_forget[c] = up(s.ctrl_forget[c]);
                d.ctrl_down[c].f32_math = d.ctrl_gain[c].f32_math = d.ctrl_forget[c].f32_math = true;
            }
        }
        size_t total = 0;
        for (int b : arenas[arena_weights].blocks) total += blocks[b].used;
        std::fprintf(stderr, "engine: weights %.2f GB on the GPU in %.1f s\n", total / 1e9, now_s() - t0);
    }

    void init_state() {
        uint8_t * host;
        step_addr = alloc(arena_act, 256, &host);
        step_map = host;
        conv_bytes = size_t(kVisits) * kConvChannels * (kConv - 1) * 4;
        conv_addr = alloc(arena_act, conv_bytes, &host);
        std::memset(host, 0, conv_bytes);
        for (const Visit & v : Model::schedule()) {
            const size_t rows = m.layers[v.layer].swa ? size_t(kRing) : size_t(max_ctx);
            kc[v.slot] = alloc(arena_kv, rows * kKvDim * 2);
            vc[v.slot] = alloc(arena_kv, rows * kKvDim * 2);
        }
        scratch = alloc(arena_kv, size_t(kHeads) * max_ctx * 4);
        attn_part = alloc(arena_kv, size_t(kHeads) * kAttnSplits * (2 + kHeadDim) * 4);
        uint8_t * lh;
        logits_addr = alloc(arena_out, size_t(kVocab) * 4, &lh);
        logits_map = reinterpret_cast<const float *>(lh);
        pstep_addr = alloc(arena_act, 16 + size_t(kChunk) * 4, &host);
        pstep_map = host;
    }

    // ---------------------------------------------------------------- recording

    void barrier() {
        stamp();
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &mb, 0, nullptr, 0, nullptr);
    }

    void dispatch(const char * pipe, const Push & p, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        if (profile) {
            std::string nm = pipe;
            if (nm.rfind("gemm", 0) == 0 && p.a[4]) nm += "[experts]";
            if (nm == "prow" || nm == "pchunk") nm += "." + std::to_string(p.u[7]);
            if (nm == "ew") nm += "." + std::to_string(p.u[0]);
            if (("+" + pending + "+").find("+" + nm + "+") == std::string::npos) pending += (pending.empty() ? "" : "+") + nm;
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.at(pipe));
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &p);
        vkCmdDispatch(cmd, gx, gy, gz);
    }

    void trace(const char * name, int visit, uint64_t addr, int n, bool is_uint = false) {
        traces.push_back({name, visit, addr, n, is_uint});
    }

    // y[z] = W[e_z] . x[z]
    void gemv(const GTensor & w, uint64_t x, uint64_t y, int n_in, int n_out, int nz = 1, uint64_t ids = 0,
              int x_stride = 0, int y_stride = 0, bool accumulate = false) {
        Push p;
        p.a[0] = w.q; p.a[1] = w.s; p.a[2] = x; p.a[3] = y; p.a[4] = ids;
        p.a[5] = w.q_expert; p.a[6] = w.s_expert;
        p.u[0] = uint32_t(n_in); p.u[1] = uint32_t(n_out); p.u[2] = uint32_t(x_stride); p.u[3] = uint32_t(y_stride);
        p.u[4] = accumulate ? 1 : 0;
        p.a[7] = w.g;
        const int rpw = w.type == INK_NVFP4 ? 8 : 4;   // rows a workgroup, as gemv.comp's RPW
        dispatch((std::string("gemv_") + fmt_name(w.type)).c_str(), p, uint32_t((n_out + rpw - 1) / rpw), uint32_t(nz));
    }

    void ew(uint32_t op, uint32_t n, std::initializer_list<uint64_t> addrs, std::initializer_list<uint32_t> us = {},
            std::initializer_list<float> fs = {}) {
        Push p;
        int i = 0;
        for (uint64_t a : addrs) p.a[i++] = a;
        p.u[0] = op; p.u[1] = n;
        i = 2;
        for (uint32_t u : us) p.u[i++] = u;
        i = 0;
        for (float f : fs) p.f[i++] = f;
        dispatch("ew", p, (n + 255) / 256);
    }

    // up to four rms norms: y_i = norm(x_i) * gamma_i
    void rmsnorm(const std::vector<std::array<uint64_t, 3>> & xyg, int n, float eps) {
        Push p;
        for (size_t z = 0; z < xyg.size(); ++z) {
            p.a[z] = xyg[z][0]; p.a[4 + z] = xyg[z][1]; p.a[8 + z] = xyg[z][2];
        }
        p.u[0] = uint32_t(n);
        p.f[0] = eps;
        dispatch("rmsnorm", p, uint32_t(xyg.size()));
    }

    void headnorm(uint64_t x, uint64_t scale, int heads, int dim, int mode, bool tau, float t) {
        Push p;
        p.a[0] = x; p.a[1] = scale; p.a[2] = step_addr;
        p.u[0] = uint32_t(dim); p.u[1] = uint32_t(mode); p.u[2] = tau ? 1 : 0;
        p.f[0] = t;
        dispatch("headnorm", p, uint32_t(heads));
    }

    void conv(uint64_t cur, const GTensor & w, int slot, int offset, uint64_t out, int n, uint64_t dyn, int per_head) {
        Push p;
        p.a[0] = cur; p.a[1] = w.q;
        p.a[2] = conv_addr + (size_t(slot) * kConvChannels + offset) * (kConv - 1) * 4;
        p.a[3] = out; p.a[4] = dyn;
        p.u[0] = uint32_t(n); p.u[1] = uint32_t(per_head);
        p.f[0] = 1.0f / std::sqrt(float((dyn ? 2 : 1) * kConv + 1));
        dispatch("conv", p, uint32_t((n + 255) / 256));
    }

    uint64_t mix(const std::vector<uint64_t> & states, const GTensor & q, int nq) {
        INK_CHECK(states.size() <= 8, "engine: more than 8 states in a depth mix");
        const uint64_t out = act(nq * kEmbd);
        Push p;
        for (size_t s = 0; s < states.size(); ++s) p.a[s] = states[s];
        p.a[8] = q.q; p.a[9] = out;
        p.u[0] = uint32_t(states.size()); p.u[1] = kEmbd;
        dispatch("mix", p, uint32_t(nq), uint32_t((kEmbd + 255) / 256));
        return out;
    }

    // loop controllers, batched: out_i = (1 - tanh f) cur_i + tanh g * msg_i
    std::vector<uint64_t> control(const std::vector<uint64_t> & cur, const std::vector<uint64_t> & msg,
                                  const GLayer & G, const std::vector<int> & cs) {
        const size_t n = cur.size();
        std::vector<uint64_t> gate(n), low(n), gain(n), forget(n), out(n);
        std::vector<std::array<uint64_t, 3>> norms;
        for (size_t i = 0; i < n; ++i) {
            gate[i] = act(2 * kEmbd);
            norms.push_back({cur[i], gate[i], 0});
            norms.push_back({msg[i], gate[i] + kEmbd * 4, 0});
        }
        for (size_t i = 0; i < norms.size(); i += 4) {
            rmsnorm(std::vector<std::array<uint64_t, 3>>(norms.begin() + i, norms.begin() + std::min(norms.size(), i + 4)), kEmbd, 1e-6f);
        }
        barrier();
        for (size_t i = 0; i < n; ++i) { low[i] = act(kGateRank); gemv(G.ctrl_down[cs[i]], gate[i], low[i], 2 * kEmbd, kGateRank); }
        barrier();
        for (size_t i = 0; i < n; ++i) {
            gain[i] = act(kEmbd);
            forget[i] = act(kEmbd);
            gemv(G.ctrl_gain[cs[i]], low[i], gain[i], kGateRank, kEmbd);
            gemv(G.ctrl_forget[cs[i]], low[i], forget[i], kGateRank, kEmbd);
        }
        barrier();
        for (size_t i = 0; i < n; ++i) { out[i] = act(kEmbd); ew(4, kEmbd, {cur[i], msg[i], gain[i], forget[i], out[i]}); }
        barrier();
        return out;
    }

    uint64_t record_layer(const Visit & vis, int vi, uint64_t cur, std::vector<uint64_t> & blks, uint64_t msgs) {
        const Layer & S = m.layers[vis.layer];
        const GLayer & G = L[vis.layer];
        const bool swa = S.swa;
        const int slot = vis.slot;
        const HParams & hp = m.hp;

        uint64_t in[3] = {cur, cur, cur};
        if (S.attn_res_query) {
            std::vector<uint64_t> st = blks;
            st.push_back(cur);
            const int nq = swa ? 1 : 3;
            const uint64_t mixed = mix(st, G.attn_res_query, nq);
            barrier();
            for (int j = 0; j < 3; ++j) in[j] = mixed + uint64_t(swa ? 0 : j) * kEmbd * 4;
        }
        if (msgs) {
            std::vector<uint64_t> o = control({in[0], in[1], in[2]},
                                              {msgs, msgs + kEmbd * 4, msgs + 2 * kEmbd * 4}, G, {0, 1, 2});
            for (int j = 0; j < 3; ++j) in[j] = o[j];
        }
        uint64_t n0 = act(kEmbd), n1, n2;
        if (swa && msgs) {
            n1 = act(kEmbd); n2 = act(kEmbd);
            rmsnorm({{in[0], n0, G.attn_norm.q}, {in[1], n1, G.attn_norm.q}, {in[2], n2, G.attn_norm.q}}, kEmbd, hp.rms_eps);
        } else if (swa) {
            rmsnorm({{in[0], n0, G.attn_norm.q}}, kEmbd, hp.rms_eps);
            n1 = n2 = n0;
        } else {
            n1 = act(kEmbd); n2 = act(kEmbd);
            rmsnorm({{in[0], n0, G.q_inp_norm.q}, {in[1], n1, G.k_inp_norm.q}, {in[2], n2, G.v_inp_norm.q}}, kEmbd, hp.rms_eps);
        }
        barrier();
        trace("attn_in_q", vi, n0, kEmbd);

        const uint64_t q = act(kQDim), kraw = act(kKvDim), vraw = act(kKvDim), r = act(kRel * kHeads),
                       sinks = act(kHeads), gate = act(kQDim);
        uint64_t dk = 0, dv = 0;
        gemv(G.wq, n0, q, kEmbd, kQDim);
        gemv(G.wk, n1, kraw, kEmbd, kKvDim);
        gemv(G.wv, n2, vraw, kEmbd, kKvDim);
        gemv(G.wrel, n0, r, kEmbd, kRel * kHeads);
        gemv(G.wsink, n0, sinks, kEmbd, kHeads);
        gemv(G.wgate, n0, gate, kEmbd, kQDim);
        if (!swa) {
            dk = act(kConv * kHeadsKv);
            dv = act(kConv * kHeadsKv);
            gemv(G.k_conv_proj, n1, dk, kEmbd, kConv * kHeadsKv);
            gemv(G.v_conv_proj, n2, dv, kEmbd, kConv * kHeadsKv);
        }
        barrier();
        const uint64_t k = act(kKvDim), v = act(kKvDim);
        conv(kraw, G.k_conv, slot, kConvOffK, k, kKvDim, dk, kHeadDim);
        conv(vraw, G.v_conv, slot, kConvOffV, v, kKvDim, dv, kHeadDim);
        headnorm(q, G.q_clip.q, kHeads, kHeadDim, 0, !swa, hp.qk_clip);
        headnorm(r, G.rel_clip.q, kHeads, kRel, 0, !swa, hp.rel_clip);
        barrier();
        headnorm(k, 0, kHeadsKv, kHeadDim, 0, false, hp.qk_clip);
        headnorm(v, 0, kHeadsKv, kHeadDim, 1, false, hp.rms_eps);
        barrier();
        trace("q", vi, q, kQDim);
        trace("k", vi, k, kKvDim);
        trace("v", vi, v, kKvDim);
        trace("r", vi, r, kRel * kHeads);
        {
            Push p;
            p.a[0] = k; p.a[1] = v; p.a[2] = kc[slot]; p.a[3] = vc[slot]; p.a[4] = step_addr;
            p.u[0] = kKvDim; p.u[1] = swa ? kRing : 0;
            dispatch("kvstore", p, kKvDim / 256);
        }
        barrier();
        const uint64_t attn_raw = act(kQDim);
        {
            Push p;
            p.a[0] = q; p.a[1] = r; p.a[2] = sinks; p.a[3] = G.rel_bias.q; p.a[4] = kc[slot]; p.a[5] = vc[slot];
            p.a[6] = attn_part; p.a[7] = scratch; p.a[8] = step_addr;
            p.u[0] = swa ? kWindow : 0; p.u[1] = uint32_t(max_ctx); p.u[2] = kHeads / kHeadsKv;
            p.u[3] = swa ? kRing : 0; p.u[4] = kAttnSplits;
            p.f[0] = 1.0f / std::sqrt(float(kHeadDim));
            dispatch("attn_split", p, kHeadsKv, kAttnSplits);
        }
        barrier();
        {
            Push p;
            p.a[0] = attn_part; p.a[1] = attn_raw; p.a[8] = step_addr;
            p.u[0] = swa ? kWindow : 0; p.u[4] = kAttnSplits;
            dispatch("attn_merge", p, kHeads, kHeadDim / 32);
        }
        barrier();
        const uint64_t attn = act(kQDim);
        ew(1, kQDim, {attn_raw, gate, attn});
        barrier();
        trace("attn", vi, attn, kQDim);
        const uint64_t o = act(kEmbd), oc = act(kEmbd);
        gemv(G.wo, attn, o, kQDim, kEmbd);
        barrier();
        conv(o, G.attn_post_conv, slot, kConvOffAttn, oc, kEmbd, 0, 0);
        barrier();
        trace("attn_out", vi, oc, kEmbd);

        uint64_t h;
        if (vis.layer % kBlock == 0) {
            blks.push_back(cur);
            h = oc;
        } else {
            h = act(kEmbd);
            ew(0, kEmbd, {cur, oc, h});
            barrier();
        }
        std::vector<uint64_t> st = blks;
        st.push_back(h);
        uint64_t x = mix(st, G.ffn_res_query, 1);
        barrier();
        if (msgs) x = control({x}, {msgs + 3 * kEmbd * 4}, G, {3})[0];
        const uint64_t xn = act(kEmbd);
        rmsnorm({{x, xn, G.ffn_norm.q}}, kEmbd, hp.rms_eps);
        barrier();
        trace("ffn_in", vi, xn, kEmbd);

        const uint64_t lg = act(kExperts), ids = act(kExpertsUsed), wts = act(kExpertsUsed);
        gemv(G.gate_inp, xn, lg, kEmbd, kExperts);
        barrier();
        trace("router", vi, lg, kExperts);
        {
            Push p;
            p.a[0] = lg; p.a[1] = G.exp_probs_b.q; p.a[2] = ids; p.a[3] = wts;
            p.f[0] = hp.route_scale;
            dispatch("topk", p, 1);
        }
        barrier();
        trace("moe_ids", vi, ids, kExpertsUsed, true);
        const uint64_t gu = act(kExpertsUsed * 2 * kFf), a = act(kExpertsUsed * kFf), ey = act(kExpertsUsed * kEmbd);
        gemv(G.gate_up_exps, xn, gu, kEmbd, 2 * kFf, kExpertsUsed, ids, 0, 2 * kFf);
        barrier();
        ew(2, kExpertsUsed * kFf, {gu, a}, {uint32_t(kFf)}, {hp.situ_beta, hp.situ_lin_beta});
        barrier();
        gemv(G.down_exps, a, ey, kFf, kEmbd, kExpertsUsed, ids, kFf, kEmbd);
        barrier();
        const uint64_t y = act(kEmbd), yc = act(kEmbd), lout = act(kEmbd);
        ew(3, kEmbd, {ey, wts, y}, {uint32_t(kExpertsUsed), uint32_t(kEmbd)});
        barrier();
        conv(y, G.ffn_post_conv, slot, kConvOffFfn, yc, kEmbd, 0, 0);
        barrier();
        trace("ffn_out", vi, yc, kEmbd);
        ew(0, kEmbd, {h, yc, lout});
        barrier();
        trace("l_out", vi, lout, kEmbd);
        return lout;
    }

    void record() {
        cmd = dcmd;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cmd, &bi));
        stamp_begin();

        const uint64_t e = act(kEmbd), x0 = act(kEmbd);
        {
            Push p;
            p.a[0] = tok_embd.q; p.a[1] = tok_embd.s; p.a[2] = e; p.a[3] = step_addr;
            p.u[0] = kEmbd; p.u[1] = tok_embd.type == GGML_BF16 ? 1 : 0;
            dispatch("embed", p, kEmbd / 256);
        }
        barrier();
        rmsnorm({{e, x0, tok_norm.q}}, kEmbd, m.hp.rms_eps);
        barrier();
        trace("embd", -1, x0, kEmbd);

        const std::vector<Visit> sched = Model::schedule();
        uint64_t x = x0, prelude = 0, bank_out = 0;
        std::vector<uint64_t> blks, prelude_blocks, bank;
        for (size_t vi = 0; vi < sched.size(); ++vi) {
            const Visit & v = sched[vi];
            const bool core = v.layer >= kLoopStart && v.layer < kLoopEnd;
            if (core && v.layer == kLoopStart) {
                if (v.pass == 0) {
                    prelude = x;
                    prelude_blocks = blks;
                } else {
                    bank.assign(blks.begin() + prelude_blocks.size() + 1, blks.end());
                    bank_out = x;
                    x = prelude;
                    blks = prelude_blocks;
                }
            }
            uint64_t msgs = 0;
            if (core && v.pass > 0) {
                std::vector<uint64_t> st = bank;
                st.push_back(bank_out);
                msgs = mix(st, L[v.layer].msg_query, kCtrl);
                barrier();
            }
            x = record_layer(v, int(vi), x, blks, msgs);
        }

        std::vector<uint64_t> st = blks;
        st.push_back(x);
        const uint64_t hm = mix(st, output_res_query, 1);
        barrier();
        const uint64_t hn = act(kEmbd);
        rmsnorm({{hm, hn, output_norm.q}}, kEmbd, m.hp.rms_eps);
        barrier();
        trace("result_norm", -1, hn, kEmbd);
        gemv(output, hn, logits_addr, kEmbd, kVocab);
        barrier();
        ew(5, kVocab, {logits_addr}, {}, {m.hp.logit_softcap});

        stamp();
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
        VK(vkEndCommandBuffer(cmd));
    }

    // ---------------------------------------------------------------- prefill
    //
    // The same forward pass over a chunk of up to kChunk tokens, recorded once into psegs. Every [token][width]
    // activation is a buffer of kChunk rows; the chunk's real size n (and its first position) is in the prompt
    // step buffer, so rows past n are never read. Matmuls are GEMMs (each weight read once a chunk), the MoE is a
    // GEMM per expert over the tokens routed to it, attention is a tiled online-softmax kernel. A visit's
    // intermediates come from a scratch region rewound at every visit; only the residual streams (layer outputs,
    // which become blocks, banks and the prelude) are kept for the whole chunk.

    uint64_t ps(size_t floats) {               // a visit's scratch
        const size_t bytes = (floats * 4 + 255) / 256 * 256;
        INK_CHECK(pscr_used + bytes <= pscr_cap, "engine: prefill scratch exhausted");
        const uint64_t a = pscr_base + pscr_used;
        pscr_used += bytes;
        return a;
    }
    uint64_t pp() { return alloc(arena_pp, size_t(kChunk) * kEmbd * 4); }   // a kept [kChunk][kEmbd] stream
    static constexpr uint64_t kRowBytes = uint64_t(kChunk) * kEmbd * 4;   // one [kChunk][kEmbd] buffer

    void p_gemm(const GTensor & w, uint64_t x, uint64_t y, int n_in, int n_out, int x_stride, int y_stride,
                uint64_t offs = 0, uint64_t list = 0, int xsel = 0) {
        Push p;
        p.a[0] = w.q; p.a[1] = w.s; p.a[2] = x; p.a[3] = y; p.a[4] = offs; p.a[5] = list;
        p.a[6] = w.q_expert; p.a[7] = w.s_expert; p.a[8] = pstep_addr;
        p.u[0] = uint32_t(n_in); p.u[1] = uint32_t(n_out); p.u[2] = uint32_t(x_stride); p.u[3] = uint32_t(y_stride);
        p.u[4] = uint32_t(xsel);
        p.a[9] = w.g;
        const bool fma = w.type == GGML_F32 || (w.type == GGML_BF16 && w.f32_math);
        INK_CHECK(!w.f32_math || fma, "engine: f32 math wanted for a " + std::string(fmt_name(w.type)) + " tensor");
        const std::string pipe_s = w.type == GGML_BF16 && fma ? "gemm_bf16_f32" : std::string("gemm_") + fmt_name(w.type);
        const char * pipe = pipe_s.c_str();
        const uint32_t bm = fma ? 64 : 128;   // gemm (f32 FMA) tiles 64 rows, gemm_cm 128
        dispatch(pipe, p, uint32_t((n_out + bm - 1) / bm), uint32_t(kChunk / 64), offs ? uint32_t(kExperts) : 1u);
    }
    void p_dense(const GTensor & w, uint64_t x, uint64_t y, int n_in, int n_out) { p_gemm(w, x, y, n_in, n_out, n_in, n_out); }

    void p_row(uint32_t op, Push p, uint32_t gx, uint32_t gy = 1) {
        p.u[7] = op;
        p.a[11] = pstep_addr;
        dispatch("prow", p, gx, gy);
    }
    void p_chunk(uint32_t op, Push p, uint32_t threads) {
        p.u[7] = op;
        p.a[11] = pstep_addr;
        dispatch("pchunk", p, (threads + 255) / 256);
    }
    // per-element over n rows of `width`: ADD (0), MULSIG (1), CTRL (4)
    void p_ew(uint32_t op, int width, std::initializer_list<uint64_t> addrs) {
        Push p;
        int i = 0;
        for (uint64_t a : addrs) p.a[i++] = a;
        p.u[0] = uint32_t(width);
        p_chunk(op, p, uint32_t(kChunk) * uint32_t(width));
    }

    // rms norms of [T][len] rows, three a dispatch; xs / ys are row strides in floats
    void p_rmsnorm(const std::vector<std::array<uint64_t, 3>> & xyg, int len, int xs, int ys, float eps) {
        for (size_t b = 0; b < xyg.size(); b += 3) {
            Push p;
            const size_t nz = std::min<size_t>(3, xyg.size() - b);
            for (size_t z = 0; z < nz; ++z) { p.a[z] = xyg[b + z][0]; p.a[4 + z] = xyg[b + z][1]; p.a[8 + z] = xyg[b + z][2]; }
            p.u[0] = uint32_t(len); p.u[1] = uint32_t(xs); p.u[2] = uint32_t(ys);
            p.f[0] = eps;
            p_row(0, p, uint32_t(kChunk), uint32_t(nz));
        }
    }

    void p_headnorm(uint64_t x, uint64_t scale, int heads, int dim, int mode, bool tau, float t) {
        Push p;
        p.a[0] = x; p.a[1] = scale;
        p.u[0] = uint32_t(dim); p.u[1] = uint32_t(mode); p.u[2] = tau ? 1 : 0; p.u[3] = uint32_t(heads);
        p.f[0] = t; p.f[1] = m.hp.log_alpha; p.f[2] = m.hp.log_floor;
        p_row(1, p, uint32_t(heads), uint32_t(kChunk));
    }

    // out [nq][kChunk][kEmbd]
    uint64_t p_mix(const std::vector<uint64_t> & states, const GTensor & q, int nq) {
        INK_CHECK(states.size() <= 8, "engine: more than 8 states in a depth mix");
        const uint64_t out = ps(size_t(nq) * kChunk * kEmbd);
        Push p;
        for (size_t s = 0; s < states.size(); ++s) p.a[s] = states[s];
        p.a[9] = q.q; p.a[10] = out;
        p.u[0] = uint32_t(states.size()); p.u[1] = kEmbd; p.u[3] = kChunk;
        p_row(2, p, uint32_t(nq), uint32_t(kChunk));
        return out;
    }

    void p_conv(uint64_t cur, const GTensor & w, int slot, int offset, uint64_t out, int c, uint64_t dyn) {
        Push p;
        p.a[0] = cur; p.a[1] = w.q;
        p.a[2] = conv_addr + (size_t(slot) * kConvChannels + offset) * (kConv - 1) * 4;
        p.a[3] = out; p.a[4] = dyn;
        p.u[0] = uint32_t(c); p.u[1] = kHeadDim; p.u[2] = kHeadsKv;
        p.f[0] = 1.0f / std::sqrt(float((dyn ? 2 : 1) * kConv + 1));
        p_chunk(5, p, uint32_t(c));
    }

    std::vector<uint64_t> p_control(const std::vector<uint64_t> & cur, const std::vector<uint64_t> & msg,
                                    const GLayer & G, const std::vector<int> & cs) {
        const size_t n = cur.size();
        std::vector<uint64_t> gate(n), low(n), gain(n), forget(n), out(n);
        std::vector<std::array<uint64_t, 3>> norms;
        for (size_t i = 0; i < n; ++i) {
            gate[i] = ps(size_t(kChunk) * 2 * kEmbd);
            norms.push_back({cur[i], gate[i], 0});
            norms.push_back({msg[i], gate[i] + kEmbd * 4, 0});
        }
        p_rmsnorm(norms, kEmbd, kEmbd, 2 * kEmbd, 1e-6f);
        barrier();
        for (size_t i = 0; i < n; ++i) {
            low[i] = ps(size_t(kChunk) * kGateRank);
            p_dense(G.ctrl_down[cs[i]], gate[i], low[i], 2 * kEmbd, kGateRank);
        }
        barrier();
        for (size_t i = 0; i < n; ++i) {
            gain[i] = ps(size_t(kChunk) * kEmbd);
            forget[i] = ps(size_t(kChunk) * kEmbd);
            p_dense(G.ctrl_gain[cs[i]], low[i], gain[i], kGateRank, kEmbd);
            p_dense(G.ctrl_forget[cs[i]], low[i], forget[i], kGateRank, kEmbd);
        }
        barrier();
        for (size_t i = 0; i < n; ++i) {
            out[i] = ps(size_t(kChunk) * kEmbd);
            p_ew(4, kEmbd, {cur[i], msg[i], gain[i], forget[i], out[i]});
        }
        barrier();
        return out;
    }

    uint64_t p_layer(const Visit & vis, uint64_t cur, std::vector<uint64_t> & blks, uint64_t msgs) {
        const Layer & S = m.layers[vis.layer];
        const GLayer & G = L[vis.layer];
        const bool swa = S.swa;
        const int slot = vis.slot;
        const HParams & hp = m.hp;
        const size_t T = kChunk;

        uint64_t in[3] = {cur, cur, cur};
        if (S.attn_res_query) {
            std::vector<uint64_t> st = blks;
            st.push_back(cur);
            const int nq = swa ? 1 : 3;
            const uint64_t mixed = p_mix(st, G.attn_res_query, nq);
            barrier();
            for (int j = 0; j < 3; ++j) in[j] = mixed + uint64_t(swa ? 0 : j) * kRowBytes;
        }
        if (msgs) {
            std::vector<uint64_t> o = p_control({in[0], in[1], in[2]},
                                                {msgs, msgs + kRowBytes, msgs + 2 * kRowBytes}, G, {0, 1, 2});
            for (int j = 0; j < 3; ++j) in[j] = o[j];
        }
        uint64_t n0 = ps(T * kEmbd), n1, n2;
        if (swa && msgs) {
            n1 = ps(T * kEmbd); n2 = ps(T * kEmbd);
            p_rmsnorm({{in[0], n0, G.attn_norm.q}, {in[1], n1, G.attn_norm.q}, {in[2], n2, G.attn_norm.q}}, kEmbd, kEmbd, kEmbd, hp.rms_eps);
        } else if (swa) {
            p_rmsnorm({{in[0], n0, G.attn_norm.q}}, kEmbd, kEmbd, kEmbd, hp.rms_eps);
            n1 = n2 = n0;
        } else {
            n1 = ps(T * kEmbd); n2 = ps(T * kEmbd);
            p_rmsnorm({{in[0], n0, G.q_inp_norm.q}, {in[1], n1, G.k_inp_norm.q}, {in[2], n2, G.v_inp_norm.q}}, kEmbd, kEmbd, kEmbd, hp.rms_eps);
        }
        barrier();

        const uint64_t q = ps(T * kQDim), kraw = ps(T * kKvDim), vraw = ps(T * kKvDim), r = ps(T * kRel * kHeads),
                       sinks = ps(T * kHeads), gate = ps(T * kQDim);
        uint64_t dk = 0, dv = 0;
        p_dense(G.wq, n0, q, kEmbd, kQDim);
        p_dense(G.wk, n1, kraw, kEmbd, kKvDim);
        p_dense(G.wv, n2, vraw, kEmbd, kKvDim);
        p_dense(G.wrel, n0, r, kEmbd, kRel * kHeads);
        p_dense(G.wsink, n0, sinks, kEmbd, kHeads);
        p_dense(G.wgate, n0, gate, kEmbd, kQDim);
        if (!swa) {
            dk = ps(T * kConv * kHeadsKv);
            dv = ps(T * kConv * kHeadsKv);
            p_dense(G.k_conv_proj, n1, dk, kEmbd, kConv * kHeadsKv);
            p_dense(G.v_conv_proj, n2, dv, kEmbd, kConv * kHeadsKv);
        }
        barrier();
        const uint64_t k = ps(T * kKvDim), v = ps(T * kKvDim);
        p_conv(kraw, G.k_conv, slot, kConvOffK, k, kKvDim, dk);
        p_conv(vraw, G.v_conv, slot, kConvOffV, v, kKvDim, dv);
        p_headnorm(q, G.q_clip.q, kHeads, kHeadDim, 0, !swa, hp.qk_clip);
        p_headnorm(r, G.rel_clip.q, kHeads, kRel, 0, !swa, hp.rel_clip);
        barrier();
        p_headnorm(k, 0, kHeadsKv, kHeadDim, 0, false, hp.qk_clip);
        p_headnorm(v, 0, kHeadsKv, kHeadDim, 1, false, hp.rms_eps);
        barrier();
        {
            Push p;
            p.a[0] = k; p.a[1] = v; p.a[2] = kc[slot]; p.a[3] = vc[slot];
            p.u[0] = kKvDim; p.u[1] = swa ? kRing : 0;
            p_chunk(6, p, uint32_t(T) * kKvDim);
        }
        barrier();
        const uint64_t attn_raw = ps(T * kQDim);
        {
            Push p;
            p.a[0] = q; p.a[1] = r; p.a[2] = sinks; p.a[3] = G.rel_bias.q; p.a[4] = kc[slot]; p.a[5] = vc[slot];
            p.a[6] = attn_raw; p.a[8] = pstep_addr;
            p.u[0] = swa ? kWindow : 0; p.u[1] = swa ? kRing : 0; p.u[2] = kHeads / kHeadsKv;
            p.f[0] = 1.0f / std::sqrt(float(kHeadDim));
            dispatch("pattn", p, uint32_t(kChunk / 16), kHeads);
        }
        barrier();
        const uint64_t attn = ps(T * kQDim);
        p_ew(1, kQDim, {attn_raw, gate, attn});
        barrier();
        const uint64_t o = ps(T * kEmbd), oc = ps(T * kEmbd);
        p_dense(G.wo, attn, o, kQDim, kEmbd);
        barrier();
        p_conv(o, G.attn_post_conv, slot, kConvOffAttn, oc, kEmbd, 0);
        barrier();

        uint64_t h;
        if (vis.layer % kBlock == 0) {
            blks.push_back(cur);
            h = oc;
        } else {
            h = ps(T * kEmbd);
            p_ew(0, kEmbd, {cur, oc, h});
            barrier();
        }
        std::vector<uint64_t> st = blks;
        st.push_back(h);
        uint64_t x = p_mix(st, G.ffn_res_query, 1);
        barrier();
        if (msgs) x = p_control({x}, {msgs + 3 * kRowBytes}, G, {3})[0];
        const uint64_t xn = ps(T * kEmbd);
        p_rmsnorm({{x, xn, G.ffn_norm.q}}, kEmbd, kEmbd, kEmbd, hp.rms_eps);
        barrier();

        const uint64_t lg = alloc(arena_pp, T * kExperts * 4), ids = alloc(arena_pp, T * kExpertsUsed * 4), wts = ps(T * kExpertsUsed);
        p_ids.push_back(ids);
        p_router.push_back(lg);
        p_dense(G.gate_inp, xn, lg, kEmbd, kExperts);
        barrier();
        {
            Push p;
            p.a[0] = lg; p.a[1] = G.exp_probs_b.q; p.a[2] = ids; p.a[3] = wts;
            p.f[0] = hp.route_scale;
            p_row(3, p, uint32_t(T));
        }
        barrier();
        const uint64_t offs = ps(kExperts + 1), list = ps(T * kExpertsUsed);
        {
            Push p;
            p.a[0] = ids; p.a[1] = offs; p.a[2] = list;
            p.u[7] = 7;
            p.a[11] = pstep_addr;
            dispatch("pchunk", p, 1);
        }
        barrier();
        const uint64_t gu = ps(T * kExpertsUsed * 2 * kFf), a = ps(T * kExpertsUsed * kFf), ey = ps(T * kExpertsUsed * kEmbd);
        p_gemm(G.gate_up_exps, xn, gu, kEmbd, 2 * kFf, kEmbd, 2 * kFf, offs, list, 0);
        barrier();
        {
            Push p;
            p.a[0] = gu; p.a[1] = a;
            p.u[0] = kFf;
            p.f[0] = hp.situ_beta; p.f[1] = hp.situ_lin_beta;
            p_chunk(2, p, uint32_t(T) * kExpertsUsed * kFf);
        }
        barrier();
        p_gemm(G.down_exps, a, ey, kFf, kEmbd, kFf, kEmbd, offs, list, 1);
        barrier();
        const uint64_t y = ps(T * kEmbd), yc = ps(T * kEmbd), lout = pp();
        {
            Push p;
            p.a[0] = ey; p.a[1] = wts; p.a[2] = y;
            p.u[0] = kEmbd;
            p_chunk(3, p, uint32_t(T) * kEmbd);
        }
        barrier();
        p_conv(y, G.ffn_post_conv, slot, kConvOffFfn, yc, kEmbd, 0);
        barrier();
        p_ew(0, kEmbd, {h, yc, lout});
        barrier();
        p_louts.push_back(lout);
        return lout;
    }

    // end the prefill segment being recorded and start the next, ordered after it by a barrier
    void next_segment() {
        VK(vkEndCommandBuffer(cmd));
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VK(vkAllocateCommandBuffers(dev, &cai, &cmd));
        psegs.push_back(cmd);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cmd, &bi));
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void record_prefill() {
        recording_prefill = true;
        cmd = pcmd;
        psegs.assign(1, pcmd);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cmd, &bi));
        stamp_begin();

        pscr_used = 0;
        const uint64_t e = ps(size_t(kChunk) * kEmbd), x0 = pp();
        {
            Push p;
            p.a[0] = tok_embd.q; p.a[1] = tok_embd.s; p.a[2] = e;
            p.u[0] = kEmbd; p.u[1] = tok_embd.type == GGML_BF16 ? 1 : 0;
            p_row(4, p, kEmbd / 256, kChunk);
        }
        barrier();
        p_rmsnorm({{e, x0, tok_norm.q}}, kEmbd, kEmbd, kEmbd, m.hp.rms_eps);
        barrier();

        const std::vector<Visit> sched = Model::schedule();
        uint64_t x = x0, prelude = 0, bank_out = 0;
        std::vector<uint64_t> blks, prelude_blocks, bank;
        for (size_t vi = 0; vi < sched.size(); ++vi) {
            const Visit & v = sched[vi];
            pscr_used = 0;   // the previous visit's intermediates are dead (every dispatch is followed by a barrier)
            const bool core = v.layer >= kLoopStart && v.layer < kLoopEnd;
            if (core && v.layer == kLoopStart) {
                if (v.pass == 0) {
                    prelude = x;
                    prelude_blocks = blks;
                } else {
                    bank.assign(blks.begin() + prelude_blocks.size() + 1, blks.end());
                    bank_out = x;
                    x = prelude;
                    blks = prelude_blocks;
                }
            }
            uint64_t msgs = 0;
            if (core && v.pass > 0) {
                std::vector<uint64_t> st = bank;
                st.push_back(bank_out);
                msgs = p_mix(st, L[v.layer].msg_query, kCtrl);
                barrier();
            }
            x = p_layer(v, x, blks, msgs);
            next_segment();
        }

        // only the chunk's last token goes through the output head: copy its rows out, then the decode kernels
        pscr_used = 0;
        std::vector<uint64_t> st = blks;
        st.push_back(x);
        INK_CHECK(st.size() <= 5, "engine: more than 5 states at the output");
        std::vector<uint64_t> last(st.size());
        {
            Push p;
            for (size_t i = 0; i < st.size(); ++i) { last[i] = ps(kEmbd); p.a[2 * i] = st[i]; p.a[2 * i + 1] = last[i]; }
            p.u[0] = kEmbd; p.u[1] = uint32_t(st.size());
            p_row(5, p, 1);
        }
        barrier();
        const uint64_t hm = ps(kEmbd), hn = ps(kEmbd);
        {
            Push p;
            for (size_t s = 0; s < last.size(); ++s) p.a[s] = last[s];
            p.a[8] = output_res_query.q; p.a[9] = hm;
            p.u[0] = uint32_t(last.size()); p.u[1] = kEmbd;
            dispatch("mix", p, 1);
        }
        barrier();
        rmsnorm({{hm, hn, output_norm.q}}, kEmbd, m.hp.rms_eps);
        barrier();
        gemv(output, hn, logits_addr, kEmbd, kVocab);
        barrier();
        ew(5, kVocab, {logits_addr}, {}, {m.hp.logit_softcap});

        stamp();
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
        VK(vkEndCommandBuffer(cmd));
        recording_prefill = false;
        size_t kept = 0;
        for (int b : arenas[arena_pp].blocks) kept += blocks[b].used;
        std::fprintf(stderr, "engine: prefill recorded, chunks of %d tokens in %zu submits, %.0f MB kept streams\n", kChunk,
                     psegs.size(), kept / 1e6);
    }

    // run the prompt in chunks; logits gets the last token's
    void prefill(const std::vector<int> & tokens, std::vector<float> & out) {
        INK_CHECK(!tokens.empty(), "engine: empty prefill");
        INK_CHECK(pos + int(tokens.size()) <= max_ctx, "engine: prompt does not fit the context");
        for (size_t c0 = 0; c0 < tokens.size(); c0 += kChunk) {
            const uint32_t n = uint32_t(std::min<size_t>(kChunk, tokens.size() - c0));
            if (n < kBatchFrom) {   // a chunk has a fixed cost; below this the decode path is faster
                for (uint32_t i = 0; i < n; ++i) step(tokens[c0 + i], out, {});
                p_last_n = 0;
                return;
            }
            const uint32_t head[4] = {uint32_t(pos), n, 0, 0};
            std::memcpy(pstep_map, head, sizeof head);
            for (uint32_t i = 0; i < n; ++i) {
                INK_CHECK(tokens[c0 + i] >= 0 && tokens[c0 + i] < kVocab, "engine: token out of range");
                const uint32_t t = uint32_t(tokens[c0 + i]);
                std::memcpy(pstep_map + 16 + 4 * i, &t, 4);
            }
            for (size_t i = 0; i < psegs.size(); ++i) {
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = 1;
                si.pCommandBuffers = &psegs[i];
                VK(vkQueueSubmit(queue, 1, &si, i + 1 == psegs.size() ? fence : VK_NULL_HANDLE));
            }
            VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            VK(vkResetFences(dev, 1, &fence));
            collect(1);
            pos += int(n);
            p_last_n = n;
        }
        out.assign(logits_map, logits_map + kVocab);
    }

    // the last chunk's per-visit layer outputs and expert ids, row by row
    void prefill_debug(const Trace2 & tr) {
        std::vector<float> buf(kEmbd);
        for (size_t vi = 0; vi < p_louts.size(); ++vi) {
            for (uint32_t t = 0; t < p_last_n; ++t) {
                const uint8_t * lo = host_any(p_louts[vi]) + size_t(t) * kEmbd * 4;
                std::memcpy(buf.data(), lo, kEmbd * 4);
                tr("l_out", int(vi), int(t), buf.data(), kEmbd);
                const uint8_t * id = host_any(p_ids[vi]) + size_t(t) * kExpertsUsed * 4;
                float f[kExpertsUsed];
                for (int k = 0; k < kExpertsUsed; ++k) { uint32_t u; std::memcpy(&u, id + 4 * k, 4); f[k] = float(u); }
                tr("moe_ids", int(vi), int(t), f, kExpertsUsed);
                tr("router", int(vi), int(t), reinterpret_cast<const float *>(host_any(p_router[vi]) + size_t(t) * kExperts * 4), kExperts);
            }
        }
    }

    const uint8_t * host_any(uint64_t addr) {
        for (const Block & B : blocks) if (B.map && addr >= B.addr && addr < B.addr + B.size) return B.map + (addr - B.addr);
        fail("engine: address is not host-visible");
    }

    // the host pointer of an activation address (inside some act block)
    const uint8_t * host_of(uint64_t addr) {
        for (int b : arenas[arena_act].blocks) {
            const Block & B = blocks[b];
            if (addr >= B.addr && addr < B.addr + B.size) return B.map + (addr - B.addr);
        }
        fail("engine: address is not in the activation arena");
    }

    void init() {
        init_device();
        init_pipes();
        const uint32_t t_sys = find_type(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                                         VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD);
        const uint32_t t_act = find_type(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD);
        const uint32_t t_out = find_type(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        arena_weights = new_arena(t_sys, size_t(1) << 30);
        arena_kv = new_arena(t_sys, size_t(1) << 30);
        arena_act = new_arena(t_act, size_t(64) << 20);
        arena_out = new_arena(t_out, size_t(4) << 20);
        init_weights();
        init_state();
        record();
        arena_pp = new_arena(t_sys, size_t(1) << 30);
        pscr_cap = size_t(1) << 30;
        pscr_base = blocks[new_block(t_sys, pscr_cap)].addr;
        record_prefill();
        std::fprintf(stderr, "engine: recorded %zu traced intermediates; KV for %d positions\n", traces.size(), max_ctx);
    }

    void reset() {
        pos = 0;
        // the conv state lives in host-visible memory: zero it from the host between steps
        uint8_t * h = const_cast<uint8_t *>(host_of(conv_addr));
        std::memset(h, 0, conv_bytes);
    }

    bool in_flight = false;
    void submit(int token) {
        INK_CHECK(!in_flight, "engine: submit while a step is in flight");
        INK_CHECK(token >= 0 && token < kVocab, "engine: token out of range");
        INK_CHECK(pos < max_ctx, "engine: context full");
        struct { uint32_t token, pos; float tau; uint32_t pad; } s{uint32_t(token), uint32_t(pos),
            m.hp.log_alpha * std::log(std::max(1.0f, float(pos + 1) / m.hp.log_floor)) + 1.0f, 0};
        std::memcpy(step_map, &s, sizeof s);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &dcmd;
        VK(vkQueueSubmit(queue, 1, &si, fence));
        in_flight = true;
    }
    void wait(std::vector<float> & out) {
        INK_CHECK(in_flight, "engine: wait with no step in flight");
        VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK(vkResetFences(dev, 1, &fence));
        in_flight = false;
        collect(0);
        out.assign(logits_map, logits_map + kVocab);
        ++pos;
    }

    void step(int token, std::vector<float> & out, const Trace & tr) {
        INK_CHECK(!in_flight, "engine: step while a step is in flight");
        INK_CHECK(token >= 0 && token < kVocab, "engine: token out of range");
        INK_CHECK(pos < max_ctx, "engine: context full");
        struct { uint32_t token, pos; float tau; uint32_t pad; } s{uint32_t(token), uint32_t(pos),
            m.hp.log_alpha * std::log(std::max(1.0f, float(pos + 1) / m.hp.log_floor)) + 1.0f, 0};
        std::memcpy(step_map, &s, sizeof s);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &dcmd;
        VK(vkQueueSubmit(queue, 1, &si, fence));
        VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        VK(vkResetFences(dev, 1, &fence));
        collect(0);
        out.assign(logits_map, logits_map + kVocab);
        if (tr) {
            std::vector<float> buf;
            for (const TraceEntry & t : traces) {
                const uint8_t * p = host_of(t.addr);
                buf.resize(t.n);
                if (t.is_uint) {
                    for (int i = 0; i < t.n; ++i) { uint32_t u; std::memcpy(&u, p + 4 * i, 4); buf[i] = float(u); }
                } else {
                    std::memcpy(buf.data(), p, size_t(t.n) * 4);
                }
                tr(t.name.c_str(), t.visit, buf.data(), t.n);
            }
        }
        ++pos;
    }

    ~Impl() {
        if (!dev) return;
        vkDeviceWaitIdle(dev);
        for (auto & [n, p] : pipes) vkDestroyPipeline(dev, p, nullptr);
        for (VkShaderModule mod : modules) vkDestroyShaderModule(dev, mod, nullptr);
        vkDestroyPipelineLayout(dev, layout, nullptr);
        for (Block & b : blocks) {
            vkDestroyBuffer(dev, b.buf, nullptr);
            vkFreeMemory(dev, b.mem, nullptr);
        }
        for (VkQueryPool q : qpool) if (q) vkDestroyQueryPool(dev, q, nullptr);
        vkDestroyFence(dev, fence, nullptr);
        vkDestroyCommandPool(dev, pool, nullptr);
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(instance, nullptr);
    }
};

Engine::Engine(const Model & m, int max_ctx, bool profile) : impl_(std::make_unique<Impl>(m, max_ctx, profile)) { impl_->init(); }
void Engine::report() { impl_->report(); }
Engine::~Engine() = default;
void Engine::reset() { impl_->reset(); }
void Engine::step(int token, std::vector<float> & logits, const Trace & trace) { impl_->step(token, logits, trace); }
void Engine::submit(int token) { impl_->submit(token); }
void Engine::wait(std::vector<float> & logits) { impl_->wait(logits); }
void Engine::prefill(const std::vector<int> & tokens, std::vector<float> & logits) { impl_->prefill(tokens, logits); }
void Engine::prefill_debug(const Trace2 & tr) { impl_->prefill_debug(tr); }

} // namespace ink
