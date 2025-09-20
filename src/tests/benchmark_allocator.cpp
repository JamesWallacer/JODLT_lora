/*************************************************************************************************************************
 * Copyright 2025 Grifcc
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
 * documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
 * WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *************************************************************************************************************************/
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <vector>
#include <string>
#include <thread>
#include <iomanip>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <random>
#include <fstream> // 添加文件流支持
// 包含我们的分配器实现
#include "utils/cuda_unified_allocator.h"

// 简单宏用于检查CUDA错误
#define CHECK_CUDA(call)                                                                               \
    do                                                                                                 \
    {                                                                                                  \
        cudaError_t err = call;                                                                        \
        if (err != cudaSuccess)                                                                        \
        {                                                                                              \
            fprintf(stderr, "CUDA Error in %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                                                        \
        }                                                                                              \
    } while (0)

// 测试内核 - 对内存进行简单操作以确保真正使用
__global__ void kernel_memset(uint8_t *data, size_t n, uint8_t value)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        data[idx] = value;
    }
}

__global__ void kernel_memaccess(uint8_t *data, size_t n, uint64_t *result)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        result[0] += data[idx];
    }
}

// 时间测量工具
class Timer
{
private:
    std::chrono::high_resolution_clock::time_point start_time;
    std::string name;
    bool running;

public:
    Timer(const std::string &name_in) : name(name_in), running(false) {}

    void start()
    {
        start_time = std::chrono::high_resolution_clock::now();
        running = true;
    }

    double stop()
    {
        if (!running)
            return 0.0;

        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
        running = false;
        return duration / 1000.0; // 转换为毫秒
    }
};

// 测试结果记录类
class BenchmarkResultRecorder
{
private:
    std::ofstream output_file;
    std::string current_test_group;

public:
    BenchmarkResultRecorder(const std::string &filename)
    {
        output_file.open(filename);
        if (!output_file.is_open())
        {
            std::cerr << "错误: 无法打开输出文件 " << filename << std::endl;
            exit(EXIT_FAILURE);
        }

        // 写入文件头
        output_file << "test_name,allocator_type,metric,avg,min,max,total\n";
    }

    ~BenchmarkResultRecorder()
    {
        if (output_file.is_open())
        {
            output_file.close();
        }
    }

    void setTestGroup(const std::string &group_name)
    {
        current_test_group = group_name;
    }

    void recordResult(const std::string &test_name, const std::string &allocator_type,
                      const std::string &metric, double avg, double min, double max, double total = 0.0)
    {
        if (!output_file.is_open())
            return;

        output_file << test_name << ","
                    << allocator_type << ","
                    << metric << ","
                    << avg << ","
                    << min << ","
                    << max << ","
                    << total << "\n";

        // 确保实时写入文件
        output_file.flush();
    }

    void recordMultiThreadResult(const std::string &test_name,
                                 int num_threads, double total_time,
                                 double avg_thread_time, double min_thread_time,
                                 double max_thread_time)
    {
        if (!output_file.is_open())
            return;

        // 使用与其他测试一致的格式
        std::string allocator_type = "unified_allocator_mt_" + std::to_string(num_threads);
        recordResult(test_name, allocator_type, "total", total_time, min_thread_time, max_thread_time, total_time);
        recordResult(test_name, allocator_type, "thread_avg", avg_thread_time, min_thread_time, max_thread_time, 0.0);
    }

    void recordPoolingTest(int iteration, double alloc_time, double free_time, double total_time)
    {
        if (!output_file.is_open())
            return;

        // 使用与其他测试一致的格式
        std::string test_name = "pooling_test";
        std::string allocator_type = iteration < 10 ? "unified_allocator_pool" : "cuda_managed_direct";
        std::string iter_suffix = std::to_string(iteration % 10);

        recordResult(test_name, allocator_type + "_" + iter_suffix, "allocate", alloc_time, 0.0, 0.0, 0.0);
        recordResult(test_name, allocator_type + "_" + iter_suffix, "free", free_time, 0.0, 0.0, 0.0);
        recordResult(test_name, allocator_type + "_" + iter_suffix, "total", total_time, 0.0, 0.0, total_time);
    }

    void recordPoolingAverage(const std::string &test_type, double avg_time)
    {
        if (!output_file.is_open())
            return;

        std::string allocator_type = test_type == "memory_pool" ? "unified_allocator_pool" : "cuda_managed_direct";
        recordResult("pooling_average", allocator_type, "avg_total", avg_time, 0.0, 0.0, avg_time);
    }
};

// 全局结果记录器实例
BenchmarkResultRecorder *g_recorder = nullptr;

enum AccessType
{
    CPU,
    GPU
};

enum TestType
{
    STANDARD_MALLOC,
    CUDA_MANAGED,
    UNIFIED_ALLOCATOR,
    CUDA_DEVICE
};

// 测试配置
struct TestConfig
{
    size_t min_size;        // 最小分配大小
    size_t max_size;        // 最大分配大小
    int num_iterations;     // 迭代次数
    int num_allocations;    // 每次迭代的分配数量
    bool access_memory;     // 是否访问内存
    AccessType access_type; // GPU访问还是CPU访问
    int num_threads;        // 线程数
    bool random_sequence;   // 是否随机释放顺序
    std::string test_name;  // 测试名称
};

// 运行单线程测试
void runSingleThreadTest(TestConfig config, const std::string &allocator_type)
{
    std::vector<double> alloc_times;
    std::vector<double> free_times;
    std::vector<double> access_times;
    std::vector<double> prefetch_times;

    // 添加设备检查
    int deviceCount = 0;
    CHECK_CUDA(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0)
    {
        std::cout << "警告: 没有找到可用的CUDA设备，禁用GPU相关测试" << std::endl;
        config.access_type = AccessType::CPU;
    }

    // 获取当前设备ID,检查是否支持prefetch
    int currentDevice = 0;
    bool supports_prefetch = false;
    if (config.access_type == AccessType::GPU)
    {
        CHECK_CUDA(cudaGetDevice(&currentDevice));
        supports_prefetch = supportsConcurrentManagedAccess(currentDevice);
    }

    CUDAUnifiedAllocator unified_allocator(192, 16);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<size_t> size_dist(config.min_size, config.max_size);

    Timer timer_alloc("Allocation");
    Timer timer_free("Free");
    Timer timer_access("Access");
    Timer timer_prefetch("Prefetch");

    uint64_t *d_result = nullptr;
    CHECK_CUDA(cudaMalloc(&d_result, sizeof(uint64_t)));
    CHECK_CUDA(cudaMemset(d_result, 0, sizeof(uint64_t)));

    for (int iter = 0; iter < config.num_iterations; iter++)
    {
        std::vector<void *> ptrs(config.num_allocations);
        std::vector<size_t> sizes(config.num_allocations);

        // 分配阶段
        timer_alloc.start();
        for (int i = 0; i < config.num_allocations; i++)
        {
            size_t size = size_dist(gen);
            sizes[i] = size;

            if (allocator_type == "cuda_managed")
            {
                CHECK_CUDA(cudaMallocManaged(&ptrs[i], size));
            }
            else if (allocator_type == "unified_allocator")
            {
                ptrs[i] = unified_allocator.malloc(size);
            }
            else if (allocator_type == "cuda_device")
            {
                CHECK_CUDA(cudaMalloc(&ptrs[i], size));
            }
            else if (allocator_type == "standard_malloc")
            {
                ptrs[i] = malloc(size);
            }
        }
        double alloc_time = timer_alloc.stop();
        alloc_times.push_back(alloc_time);

        // 预取阶段(仅适用于GPU访问，并且支持prefetch)
        if (config.access_type == AccessType::GPU && supports_prefetch && (allocator_type == "cuda_managed" || allocator_type == "unified_allocator"))
        {
            timer_prefetch.start();

            if (allocator_type == "cuda_managed")
            {
                for (int i = 0; i < config.num_allocations; i++)
                {
                    if (sizes[i] >= LARGE_MEMORY_THRESHOLD)
                    {
                        CHECK_CUDA(cudaMemPrefetchAsync(ptrs[i], sizes[i], currentDevice));
                    }
                }
            }
            else if (allocator_type == "unified_allocator")
            {
                // 使用正确的设备ID
                unified_allocator.prefetchLargeBlocksToDevice(currentDevice);
            }

            CHECK_CUDA(cudaDeviceSynchronize());
            double prefetch_time = timer_prefetch.stop();
            prefetch_times.push_back(prefetch_time);
        }

        // 内存访问阶段
        if (config.access_memory)
        {
            cudaStream_t stream;
            CHECK_CUDA(cudaStreamCreate(&stream));

            std::vector<void *> host_ptrs(config.num_allocations);
            std::vector<void *> device_ptrs(config.num_allocations);
            // 对于标准malloc和cuda_device，GPU访问需要cudaMemcpyHostToDevice，cpu访问需要cudaMemcpyDeviceToHost,因此需要分配内存
            for (int i = 0; i < config.num_allocations; i++)
            {
                if (allocator_type == "standard_malloc" && config.access_type == AccessType::GPU)
                {
                    CHECK_CUDA(cudaMalloc(&device_ptrs[i], sizes[i]));
                }
                else if (allocator_type == "cuda_device" && config.access_type == AccessType::CPU)
                {
                    host_ptrs[i] = malloc(sizes[i]);
                }
            }
            cudaDeviceSynchronize();
            timer_access.start();
            for (int i = 0; i < config.num_allocations; i++)
            {

                // CPU -> cudaMallocManaged
                // CPU -> Unified Allocator
                // CPU -> standard_malloc
                // CPU -> cudaMalloc  需要cudaMemcpyDeviceToHost

                // GPU -> cudaMallocManaged
                // GPU -> Unified Allocator
                // GPU -> cudaMalloc
                // GPU -> standard_malloc 需要cudaMemcpyHostToDevice
                // GPU访问
                if (config.access_type == AccessType::GPU)
                {
                    uint8_t *data = nullptr;
                    if (allocator_type == "standard_malloc")
                    {
                        CHECK_CUDA(cudaMemcpyAsync(device_ptrs[i], ptrs[i], sizes[i], cudaMemcpyHostToDevice, stream));
                        data = (uint8_t *)device_ptrs[i];
                    }
                    else
                    {
                        data = (uint8_t *)ptrs[i];
                    }
                    int threads = 1024;
                    int blocks = (sizes[i] + threads - 1) / threads;
                    kernel_memaccess<<<blocks, threads, 0, stream>>>(data, sizes[i], d_result);
                }
                // CPU访问
                else if (config.access_type == AccessType::CPU)
                {
                    uint8_t *data = nullptr;
                    if (allocator_type == "cuda_device")
                    {
                        CHECK_CUDA(cudaMemcpyAsync(host_ptrs[i], ptrs[i], sizes[i], cudaMemcpyDeviceToHost, stream));
                        data = (uint8_t *)host_ptrs[i];
                    }
                    else
                    {
                        data = (uint8_t *)ptrs[i];
                    }
                    cudaStreamSynchronize(stream);
                    for (size_t j = 0; j < sizes[i]; j++)
                    {
                        data[j] = 1.0f;
                    }
                }
            }
            cudaStreamSynchronize(stream);
            double access_time = timer_access.stop();
            access_times.push_back(access_time);

            // 释放额外的内存
            for (int i = 0; i < config.num_allocations; i++)
            {
                if (allocator_type == "standard_malloc" && config.access_type == AccessType::GPU)
                {
                    CHECK_CUDA(cudaFree(device_ptrs[i]));
                }
                else if (allocator_type == "cuda_device" && config.access_type == AccessType::CPU)
                {
                    free(host_ptrs[i]);
                }
            }
        }

        // 随机释放顺序
        if (config.random_sequence)
        {
            std::shuffle(ptrs.begin(), ptrs.end(), gen);
        }

        // 释放阶段
        timer_free.start();
        for (int i = 0; i < config.num_allocations; i++)
        {
            if (allocator_type == "cuda_managed" || allocator_type == "cuda_device")
            {
                CHECK_CUDA(cudaFree(ptrs[i]));
            }
            else if (allocator_type == "unified_allocator")
            {
                unified_allocator.free(ptrs[i]);
            }
            else
            {
                free(ptrs[i]);
            }
        }
        double free_time = timer_free.stop();
        free_times.push_back(free_time);
    }

    CHECK_CUDA(cudaFree(d_result));

    // 计算和报告结果
    auto calculate_stats = [](const std::vector<double> &times)
    {
        if (times.empty())
            return std::make_tuple(0.0, 0.0, 0.0);
        double avg = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        double min = *std::min_element(times.begin(), times.end());
        double max = *std::max_element(times.begin(), times.end());
        return std::make_tuple(avg, min, max);
    };

    auto [avg_alloc, min_alloc, max_alloc] = calculate_stats(alloc_times);
    auto [avg_free, min_free, max_free] = calculate_stats(free_times);
    auto [avg_access, min_access, max_access] = calculate_stats(access_times);
    auto [avg_prefetch, min_prefetch, max_prefetch] = calculate_stats(prefetch_times);

    double total_avg = avg_alloc + avg_free + avg_access + avg_prefetch;

    // 记录结果到文件
    if (g_recorder)
    {
        g_recorder->recordResult(config.test_name, allocator_type, "allocate", avg_alloc, min_alloc, max_alloc);
        g_recorder->recordResult(config.test_name, allocator_type, "free", avg_free, min_free, max_free);

        if (config.access_memory)
        {
            g_recorder->recordResult(config.test_name, allocator_type, "access", avg_access, min_access, max_access);
        }
        else
        {
            g_recorder->recordResult(config.test_name, allocator_type, "access", NAN, NAN, NAN);
        }

        if (!prefetch_times.empty())
        {
            g_recorder->recordResult(config.test_name, allocator_type, "prefetch", avg_prefetch, min_prefetch, max_prefetch);
        }

        g_recorder->recordResult(config.test_name, allocator_type, "total", total_avg, 0.0, 0.0, total_avg);
    }

    // 同时还保留控制台输出，以便实时查看
    std::cout << "===== " << config.test_name << " - " << allocator_type << " =====" << std::endl;
    std::cout << "分配: 平均 " << avg_alloc << "ms, 最小 " << min_alloc << "ms, 最大 " << max_alloc << "ms" << std::endl;
    std::cout << "释放: 平均 " << avg_free << "ms, 最小 " << min_free << "ms, 最大 " << max_free << "ms" << std::endl;

    if (config.access_memory)
    {
        std::cout << "访问: 平均 " << avg_access << "ms, 最小 " << min_access << "ms, 最大 " << max_access << "ms" << std::endl;
    }

    if (!prefetch_times.empty())
    {
        std::cout << "预取: 平均 " << avg_prefetch << "ms, 最小 " << min_prefetch << "ms, 最大 " << max_prefetch << "ms" << std::endl;
    }

    std::cout << "总计: 平均 " << total_avg << "ms" << std::endl;
    std::cout << std::endl;
}

// 多线程测试函数,测试多线程分配和释放
void threadFunction(CUDAUnifiedAllocator *allocator, int thread_id,
                    size_t min_size, size_t max_size, int num_allocs,
                    AccessType access_type, bool random_free,
                    std::vector<double> *thread_times)
{

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<size_t> size_dist(min_size, max_size);

    std::vector<void *> ptrs(num_allocs);
    std::vector<size_t> sizes(num_allocs);

    // 获取当前设备ID,检查是否支持prefetch
    int currentDevice = 0;
    bool supports_prefetch = false;
    if (access_type == AccessType::GPU)
    {
        CHECK_CUDA(cudaGetDevice(&currentDevice));
        supports_prefetch = supportsConcurrentManagedAccess(currentDevice);
    }

    auto start_time = std::chrono::high_resolution_clock::now();

    // 分配
    for (int i = 0; i < num_allocs; i++)
    {
        size_t size = size_dist(gen);
        sizes[i] = size;
        ptrs[i] = allocator->malloc(size);
    }

    // 如果启用GPU，则预取大内存块
    if (access_type == AccessType::GPU && supports_prefetch)
    {
        for (int i = 0; i < num_allocs; i++)
        {
            if (sizes[i] >= LARGE_MEMORY_THRESHOLD)
            {
                // 使用正确的设备ID和API
                allocator->prefetchMemory(ptrs[i], currentDevice);
            }
        }
    }

    // 随机释放顺序
    if (random_free)
    {
        std::shuffle(ptrs.begin(), ptrs.end(), gen);
    }

    // 释放
    for (int i = 0; i < num_allocs; i++)
    {
        allocator->free(ptrs[i]);
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count() / 1000.0;

    (*thread_times)[thread_id] = duration;
}

// 运行多线程测试
void runMultiThreadTest(TestConfig config)
{
    // 添加设备检查
    int deviceCount = 0;
    CHECK_CUDA(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0)
    {
        std::cout << "警告: 没有找到可用的CUDA设备，禁用GPU相关测试" << std::endl;
        config.access_type = AccessType::CPU;
    }

    CUDAUnifiedAllocator allocator(192, 16);
    std::vector<std::thread> threads;
    std::vector<double> thread_times(config.num_threads);

    auto start_time = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < config.num_threads; i++)
    {
        threads.emplace_back(threadFunction, &allocator, i,
                             config.min_size, config.max_size,
                             config.num_allocations / config.num_threads,
                             config.access_type, config.random_sequence,
                             &thread_times);
    }

    for (auto &t : threads)
    {
        t.join();
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double total_duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count() / 1000.0;

    double avg_thread_time = std::accumulate(thread_times.begin(), thread_times.end(), 0.0) / config.num_threads;
    double min_thread_time = *std::min_element(thread_times.begin(), thread_times.end());
    double max_thread_time = *std::max_element(thread_times.begin(), thread_times.end());

    // 记录结果
    if (g_recorder)
    {
        g_recorder->recordMultiThreadResult(config.test_name, config.num_threads,
                                            total_duration, avg_thread_time,
                                            min_thread_time, max_thread_time);
    }

    // 控制台输出保持不变
    std::cout << "===== 多线程测试: " << config.num_threads << " 线程 =====" << std::endl;
    std::cout << "总时间: " << total_duration << "ms" << std::endl;
    std::cout << "线程平均时间: " << avg_thread_time << "ms" << std::endl;
    std::cout << "最快线程: " << min_thread_time << "ms" << std::endl;
    std::cout << "最慢线程: " << max_thread_time << "ms" << std::endl;
    std::cout << std::endl;
}

// 测试统一内存分配器在不同场景下的性能
int main()
{
    // 创建结果记录器
    std::string result_filename = "allocator_benchmark_results.csv";
    g_recorder = new BenchmarkResultRecorder(result_filename);

    // 检查CUDA设备是否可用
    int deviceCount = 0;
    CHECK_CUDA(cudaGetDeviceCount(&deviceCount));

    if (deviceCount == 0)
    {
        std::cout << "警告: 系统没有可用的CUDA设备。将仅运行CPU测试。" << std::endl;
    }
    else
    {
        // 打印设备信息
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        bool supports_prefetch = supportsConcurrentManagedAccess(0);

        std::cout << "============== 设备信息 ==============" << std::endl;
        std::cout << "设备名称: " << prop.name << std::endl;
        std::cout << "计算能力: " << prop.major << "." << prop.minor << std::endl;
        std::cout << "总内存: " << prop.totalGlobalMem / (1024 * 1024) << " MB" << std::endl;
        std::cout << "内存位宽: " << prop.memoryBusWidth << " bits" << std::endl;
        std::cout << "SM数量: " << prop.multiProcessorCount << std::endl;
        std::cout << "每个SM的最大线程数: " << prop.maxThreadsPerMultiProcessor << std::endl;
        std::cout << "每个块的最大线程数: " << prop.maxThreadsPerBlock << std::endl;
        std::cout << "设备数量: " << deviceCount << std::endl;
        std::cout << "支持并发托管访问(Prefetch): " << (supports_prefetch ? "是" : "否") << std::endl;
        std::cout << "======================================" << std::endl
                  << std::endl;
    }

    // 测试配置
    std::vector<TestConfig> configs = {
        // 小内存测试-随机释放-CPU访问(4KB - 64KB)
        {
            4 * 1024,        // 最小分配大小: 4KB
            64 * 1024,       // 最大分配大小: 64KB
            10,              // 迭代次数: 10
            1000,            // 每次迭代的分配数量: 1000
            true,            // 访问内存: 是
            AccessType::CPU, // CPU访问
            1,               // 线程数: 1
            true,            // 随机释放顺序: 是
            "小内存测试(CPU访问)"},
        // 小内存测试-随机释放-GPU访问(4KB - 64KB)
        {
            4 * 1024,        // 最小分配大小: 4KB
            64 * 1024,       // 最大分配大小: 64KB
            10,              // 迭代次数: 10
            1000,            // 每次迭代的分配数量: 1000
            true,            // 访问内存: 是
            AccessType::GPU, // GPU访问
            1,               // 线程数: 1
            true,            // 随机释放顺序: 是
            "小内存测试(GPU访问)"},

        // 中等内存测试-随机释放-CPU访问(128KB - 512KB)
        {
            128 * 1024,      // 最小分配大小: 128KB
            512 * 1024,      // 最大分配大小: 512KB
            10,              // 迭代次数: 10
            100,             // 每次迭代的分配数量: 100
            true,            // 访问内存: 是
            AccessType::CPU, // CPU访问
            1,               // 线程数: 1
            true,            // 随机释放顺序: 是
            "中等内存测试(CPU访问)"},
        // 中等内存测试-随机释放-GPU访问(128KB - 512KB)
        {
            128 * 1024,      // 最小分配大小: 128KB
            512 * 1024,      // 最大分配大小: 512KB
            10,              // 迭代次数: 10
            100,             // 每次迭代的分配数量: 100
            true,            // 访问内存: 是
            AccessType::GPU, // GPU访问
            1,               // 线程数: 1
            true,            // 随机释放顺序: 是
            "中等内存测试(GPU访问)"},

        // 大内存分配测试(1MB - 8MB)

        // 大内存测试-随机释放-CPU访问(1MB - 8MB)
        {
            1 * 1024 * 1024, // 最小分配大小: 1MB
            8 * 1024 * 1024, // 最大分配大小: 8MB
            5,               // 迭代次数: 5
            20,              // 每次迭代的分配数量: 20
            true,            // 访问内存: 是
            AccessType::CPU, // CPU访问
            1,               // 线程数: 1
            true,            // 随机释放顺序: 是
            "大内存分配(CPU访问)"},
        // 大内存测试-随机释放-GPU访问(1MB - 8MB)
        {
            1 * 1024 * 1024, // 最小分配大小: 1MB
            8 * 1024 * 1024, // 最大分配大小: 8MB
            5,               // 迭代次数: 5
            20,              // 每次迭代的分配数量: 20
            true,            // 访问内存: 是
            AccessType::GPU, // GPU访问
            1,               // 线程数: 1
            true,            // 随机释放顺序: 是
            "大内存分配(GPU访问)"},

        // 混合大小测试-随机释放-CPU访问(4KB - 4MB)
        {
            4 * 1024,        // 最小分配大小: 4KB
            4 * 1024 * 1024, // 最大分配大小: 4MB
            5,               // 迭代次数: 5
            100,             // 每次迭代的分配数量: 100
            true,            // 访问内存: 是
            AccessType::CPU, // CPU访问
            1,               // 线程数: 1
            true,            // 随机释放顺序: 是
            "混合大小分配(CPU访问)"},

        // 混合大小测试-随机释放-GPU访问(4KB - 4MB)
        {
            4 * 1024,        // 最小分配大小: 4KB
            4 * 1024 * 1024, // 最大分配大小: 4MB
            5,               // 迭代次数: 5
            100,             // 每次迭代的分配数量: 100
            true,            // 访问内存: 是
            AccessType::GPU, // GPU访问
            1,               // 线程数: 1
            true,            // 随机释放顺序: 是
            "混合大小分配(GPU访问)"},

        // 特定大小内存块测试-随机释放-CPU访问(1MB)
        {
            1 * 1024 * 1024, // 最小分配大小: 1MB
            1 * 1024 * 1024, // 最大分配大小: 1MB
            10,              // 迭代次数: 10
            50,              // 每次迭代的分配数量: 50
            true,            // 访问内存: 是
            AccessType::CPU, // GPU访问
            1,               // 线程数: 1
            true,            // 随机释放顺序: 否
            "1MB特定大小内存块测试(CPU访问)"},

        // 特定大小内存块测试-随机释放-GPU访问(1MB)
        {
            1 * 1024 * 1024, // 最小分配大小: 1MB
            1 * 1024 * 1024, // 最大分配大小: 1MB
            10,              // 迭代次数: 10
            50,              // 每次迭代的分配数量: 50
            true,            // 访问内存: 是
            AccessType::GPU, // GPU访问
            1,               // 线程数: 1
            true,            // 随机释放顺序: 否
            "1MB特定大小内存块测试(GPU访问)"}};

    // 1MB连续分配释放测试 - 检测内存池效果
    TestConfig pooling_test_config =
        {
            1 * 1024 * 1024, // 最小分配大小: 1MB
            1 * 1024 * 1024, // 最大分配大小: 1MB
            20,              // 迭代次数: 20
            10,              // 每次迭代的分配数量: 10
            false,           // 访问内存: 否
            AccessType::GPU, // GPU访问
            1,               // 线程数: 1
            true,            // 随机释放顺序: 是
            "1MB重复分配释放测试(内存池效率)"};

    // 多线程测试配置
    std::vector<TestConfig> mt_configs = {
        // 多线程小内存分配释放测试
        {
            4 * 1024,        // 最小分配大小: 4KB
            64 * 1024,       // 最大分配大小: 64KB
            1,               // 迭代次数: 1(多线程测试中忽略)
            4000,            // 总分配数量: 4000
            false,           // 访问内存: 否
            AccessType::GPU, // 多线程测试中不测试访问,默认GPU, 在支持concurrentManagedAccess的情况下测试Prefetch的性能
            4,               // 线程数: 4
            true,            // 随机释放顺序: 是
            "多线程小内存分配释放(4线程GPU)"},

        // 多线程混合内存分配测试
        {
            4 * 1024,        // 最小分配大小: 4KB
            2 * 1024 * 1024, // 最大分配大小: 2MB
            1,               // 迭代次数: 1(多线程测试中忽略)
            2000,            // 总分配数量: 2000
            false,           // 访问内存: 否
            AccessType::GPU, // 多线程测试中不测试访问,默认GPU, 在支持concurrentManagedAccess的情况下测试Prefetch的性能
            8,               // 线程数: 8
            true,            // 随机释放顺序: 是
            "多线程混合内存分配测试(8线程GPU)"}};

    // 执行单线程对比测试
    for (auto &config : configs)
    {
        // 标准malloc/free
        runSingleThreadTest(config, "standard_malloc");

        // CUDA Managed Memory(cudaMallocManaged)
        runSingleThreadTest(config, "cuda_managed");

        // 我们的统一内存分配器
        runSingleThreadTest(config, "unified_allocator");

        // 普通的cudaMalloc
        runSingleThreadTest(config, "cuda_device");

        std::cout << "--------------------------------------------------" << std::endl;
    }

    // 执行多线程测试
    for (const auto &config : mt_configs)
    {
        runMultiThreadTest(config);
    }

    // 执行1MB连续分配释放测试
    {
        std::cout << "1MB连续分配释放测试" << std::endl;
        std::cout << "--------------------------------------------------" << std::endl;
        runSingleThreadTest(pooling_test_config, "cuda_device");
        runSingleThreadTest(pooling_test_config, "unified_allocator");
        runSingleThreadTest(pooling_test_config, "cuda_managed");
    }

    // 连续分配释放测试 - 检测内存池效果
    std::cout << "4KB - 2MB连续分配释放测试(内存池效率)" << std::endl;
    std::cout << "--------------------------------------------------" << std::endl;

    {
        CUDAUnifiedAllocator unified_allocator(192, 16);

        Timer timer("PoolAllocation");
        std::vector<void *> ptrs(100);
        std::vector<size_t> sizes(100);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<size_t> size_dist(4 * 1024, 2 * 1024 * 1024); // 4KB - 2MB

        // 初始化大小
        for (int i = 0; i < 100; i++)
        {
            sizes[i] = size_dist(gen);
        }

        // 预热 - 首次分配
        for (int i = 0; i < 100; i++)
        {
            ptrs[i] = unified_allocator.malloc(sizes[i]);
        }

        // 释放
        for (int i = 0; i < 100; i++)
        {
            unified_allocator.free(ptrs[i]);
        }

        // 计时 - 连续分配释放10次
        double total_time = 0.0;

        for (int iter = 0; iter < 10; iter++)
        {
            // 分配
            timer.start();
            for (int i = 0; i < 100; i++)
            {
                ptrs[i] = unified_allocator.malloc(sizes[i]);
            }
            double alloc_time = timer.stop();

            // 释放
            timer.start();
            for (int i = 0; i < 100; i++)
            {
                unified_allocator.free(ptrs[i]);
            }
            double free_time = timer.stop();

            // 记录每次迭代的结果
            if (g_recorder)
            {
                g_recorder->recordPoolingTest(iter, alloc_time, free_time, alloc_time + free_time);
            }

            std::cout << "迭代 " << iter << ": 分配 " << alloc_time << "ms, 释放 " << free_time
                      << "ms, 总计 " << (alloc_time + free_time) << "ms" << std::endl;
            total_time += (alloc_time + free_time);
        }

        // 记录平均结果
        if (g_recorder)
        {
            g_recorder->recordPoolingAverage("memory_pool", total_time / 10.0);
        }

        std::cout << "内存池 10次迭代平均时间: " << (total_time / 10.0) << "ms" << std::endl;
    }

    // 对比不使用内存池
    {
        Timer timer("DirectAllocation");
        std::vector<void *> ptrs(100);
        std::vector<size_t> sizes(100);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<size_t> size_dist(4 * 1024, 2 * 1024 * 1024); // 4KB - 2MB

        // 初始化大小
        for (int i = 0; i < 100; i++)
        {
            sizes[i] = size_dist(gen);
        }

        // 计时 - 连续分配释放10次
        double total_time = 0.0;

        for (int iter = 0; iter < 10; iter++)
        {
            // 分配
            timer.start();
            for (int i = 0; i < 100; i++)
            {
                CHECK_CUDA(cudaMallocManaged(&ptrs[i], sizes[i]));
            }
            double alloc_time = timer.stop();

            // 释放
            timer.start();
            for (int i = 0; i < 100; i++)
            {
                CHECK_CUDA(cudaFree(ptrs[i]));
            }
            double free_time = timer.stop();

            // 记录每次迭代的结果
            if (g_recorder)
            {
                g_recorder->recordPoolingTest(iter + 10, alloc_time, free_time, alloc_time + free_time); // 偏移10以区分
            }

            std::cout << "迭代 " << iter << ": 分配 " << alloc_time << "ms, 释放 " << free_time
                      << "ms, 总计 " << (alloc_time + free_time) << "ms" << std::endl;
            total_time += (alloc_time + free_time);
        }

        // 记录平均结果
        if (g_recorder)
        {
            g_recorder->recordPoolingAverage("direct_allocation", total_time / 10.0);
        }

        std::cout << "直接分配 10次迭代平均时间: " << (total_time / 10.0) << "ms" << std::endl;
    }

    // 清理资源
    delete g_recorder;

    return 0;
}
