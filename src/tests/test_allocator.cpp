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
#include <gtest/gtest.h>
#include "utils/cuda_unified_allocator.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h> // 添加CUDA设备参数头文件
#include <thread>
#include <vector>
#include <future>

// 测试内存分配和访问的CUDA核函数
__global__ void checkMemoryKernel(int* data, int size, int value, bool* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if (data[idx] != value) {
            *result = false;
        }
    }
}

// 在CUDA设备上填充内存的核函数
__global__ void fillMemoryKernel(int* data, int size, int value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        data[idx] = value;
    }
}

class CUDAUnifiedAllocatorTest : public ::testing::Test {
protected:
    CUDAUnifiedAllocator* allocator;
    
    void SetUp() override {
        allocator = new CUDAUnifiedAllocator();
    }
    
    void TearDown() override {
        delete allocator;
    }
    
    // 在GPU上验证内存
    bool verifyMemoryOnGPU(int* data, int size, int expected_value) {
        bool* d_result;
        bool h_result = true;
        
        cudaMallocManaged(&d_result, sizeof(bool));
        *d_result = true;
        
        int blockSize = 256;
        int numBlocks = (size + blockSize - 1) / blockSize;
        
        // 修复CUDA核函数调用语法
        checkMemoryKernel<<<numBlocks, blockSize>>>(data, size, expected_value, d_result);
        cudaDeviceSynchronize();
        
        cudaMemcpy(&h_result, d_result, sizeof(bool), cudaMemcpyDeviceToHost);
        cudaFree(d_result);
        
        return h_result;
    }
    
    // 在GPU上填充内存
    void fillMemoryOnGPU(int* data, int size, int value) {
        int blockSize = 256;
        int numBlocks = (size + blockSize - 1) / blockSize;
        
        // 修复CUDA核函数调用语法
        fillMemoryKernel<<<numBlocks, blockSize>>>(data, size, value);
        cudaDeviceSynchronize();
    }
};

// 测试基本的分配和释放功能
TEST_F(CUDAUnifiedAllocatorTest, BasicAllocationAndFree) {
    const size_t size = 1024 * sizeof(int);
    int* data = static_cast<int*>(allocator->malloc(size));
    
    ASSERT_NE(data, nullptr);
    
    // 在CPU上写入数据
    for (int i = 0; i < 1024; i++) {
        data[i] = i;
    }
    
    // 验证数据
    for (int i = 0; i < 1024; i++) {
        EXPECT_EQ(data[i], i);
    }
    
    // 释放内存
    allocator->free(data);
}

// 测试内存重用功能
TEST_F(CUDAUnifiedAllocatorTest, MemoryReuse) {
    const size_t size = 1024 * sizeof(int);
    
    // 第一次分配
    int* data1 = static_cast<int*>(allocator->malloc(size));
    ASSERT_NE(data1, nullptr);
    
    // 用特定值填充
    for (int i = 0; i < 1024; i++) {
        data1[i] = 42;
    }
    
    // 释放内存
    allocator->free(data1);
    
    // 第二次分配，应该重用相同的内存块
    int* data2 = static_cast<int*>(allocator->malloc(size));
    ASSERT_NE(data2, nullptr);
    
    // 验证内存是否被重用（指针值应该相同）
    EXPECT_EQ(data1, data2);
    
    allocator->free(data2);
}

// 测试多个内存块的分配和释放
TEST_F(CUDAUnifiedAllocatorTest, MultipleAllocations) {
    const int numAllocs = 10;
    std::vector<void*> allocs;
    
    // 分配多个不同大小的内存块
    for (int i = 0; i < numAllocs; i++) {
        size_t size = (i + 1) * 1024 * sizeof(int);
        void* ptr = allocator->malloc(size);
        ASSERT_NE(ptr, nullptr);
        allocs.push_back(ptr);
    }
    
    // 随机顺序释放
    std::vector<int> releaseOrder = {3, 7, 0, 5, 9, 1, 6, 2, 4, 8};
    for (int i : releaseOrder) {
        allocator->free(allocs[i]);
    }
    
    // 再次分配，测试内存池功能
    void* ptr = allocator->malloc(1024 * sizeof(int));
    ASSERT_NE(ptr, nullptr);
    allocator->free(ptr);
}

// 测试大内存块的处理
TEST_F(CUDAUnifiedAllocatorTest, LargeMemoryAllocation) {
    // 分配超过LARGE_MEMORY_THRESHOLD的内存
    const size_t large_size = 2 * LARGE_MEMORY_THRESHOLD;
    int* large_data = static_cast<int*>(allocator->malloc(large_size));
    
    ASSERT_NE(large_data, nullptr);
    
    // 测试能否在CPU上使用
    for (size_t i = 0; i < large_size / sizeof(int); i++) {
        large_data[i] = static_cast<int>(i);
    }
    
    // 测试能否在GPU上使用
    EXPECT_TRUE(verifyMemoryOnGPU(large_data, large_size / sizeof(int), -1) == false);
    
    // 在GPU上修改数据
    fillMemoryOnGPU(large_data, large_size / sizeof(int), 42);
    
    // 验证GPU修改的数据在CPU可见
    for (size_t i = 0; i < 100; i++) {  // 只检查部分数据以加快测试速度
        EXPECT_EQ(large_data[i], 42);
    }
    
    allocator->free(large_data);
    
    // 分配后立即释放大内存，不应该进入内存池
    large_data = static_cast<int*>(allocator->malloc(large_size * 2));
    ASSERT_NE(large_data, nullptr);
    allocator->free(large_data);
    
    // 在两次大内存分配之间分配其他内存，增加地址变化的概率
    void* temp = allocator->malloc(1024 * sizeof(int));
    ASSERT_NE(temp, nullptr);
    allocator->free(temp);

    // 再次分配相同大小，不应该重用（大于LARGE_MEMORY_THRESHOLD*2的内存不会被放入池中）
    int* large_data2 = static_cast<int*>(allocator->malloc(large_size * 2));
    ASSERT_NE(large_data2, nullptr);
    EXPECT_NE(large_data, large_data2);
    
    allocator->free(large_data2);
}

// 测试预取功能
TEST_F(CUDAUnifiedAllocatorTest, PrefetchMemory) {
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount < 1) {
        GTEST_SKIP() << "No CUDA devices available for testing";
    }
    
    const size_t size = 1024 * sizeof(int);
    int* data = static_cast<int*>(allocator->malloc(size));
    ASSERT_NE(data, nullptr);
    
    // 初始化数据
    for (int i = 0; i < 1024; i++) {
        data[i] = i;
    }
    
    // 预取到当前GPU设备
    int deviceId;
    cudaGetDevice(&deviceId);
    bool prefetchResult = allocator->prefetchMemory(data, deviceId);
    
    // 预取结果可能因设备不同而不同，某些设备可能不支持预取
    if (prefetchResult) {
        // 如果预取成功，测试GPU访问速度（这只是功能测试，不测量性能）
        fillMemoryOnGPU(data, 1024, 99);
        
        for (int i = 0; i < 1024; i++) {
            EXPECT_EQ(data[i], 99);
        }
    }
    
    // 预取到CPU
    allocator->prefetchMemory(data, cudaCpuDeviceId);
    
    // 修改数据并验证
    for (int i = 0; i < 1024; i++) {
        data[i] = i * 2;
    }
    
    for (int i = 0; i < 1024; i++) {
        EXPECT_EQ(data[i], i * 2);
    }
    
    allocator->free(data);
}

// 测试预取大内存块功能
TEST_F(CUDAUnifiedAllocatorTest, PrefetchLargeBlocks) {
    // 分配几个大内存块
    const size_t large_size = LARGE_MEMORY_THRESHOLD + 1024;
    std::vector<int*> large_blocks;
    
    for (int i = 0; i < 3; i++) {
        int* ptr = static_cast<int*>(allocator->malloc(large_size));
        ASSERT_NE(ptr, nullptr);
        large_blocks.push_back(ptr);
    }
    
    // 预取所有大内存块到当前GPU
    int deviceId;
    cudaGetDevice(&deviceId);
    allocator->prefetchLargeBlocksToDevice(deviceId);
    
    // 在GPU上填充一些数据
    for (auto ptr : large_blocks) {
        fillMemoryOnGPU(ptr, 1024, 42);  // 只填充部分数据
    }
    
    // 预取到CPU
    allocator->prefetchLargeBlocksToCPU();
    
    // 在CPU上验证
    for (auto ptr : large_blocks) {
        for (int i = 0; i < 1024; i++) {
            EXPECT_EQ(ptr[i], 42);
        }
    }
    
    // 清理
    for (auto ptr : large_blocks) {
        allocator->free(ptr);
    }
}

// 测试清空内存池功能
TEST_F(CUDAUnifiedAllocatorTest, ClearMemoryPool) {
    std::vector<void*> ptrs;
    const size_t size = 1024 * sizeof(int);
    
    // 分配多个内存块
    for (int i = 0; i < 5; i++) {
        void* ptr = allocator->malloc(size);
        ASSERT_NE(ptr, nullptr);
        ptrs.push_back(ptr);
    }
    
    // 释放到内存池
    for (auto ptr : ptrs) {
        allocator->free(ptr);
    }
    
    // 清空内存池
    allocator->clear();
}

// 测试边界条件
TEST_F(CUDAUnifiedAllocatorTest, EdgeCases) {
    // 测试零大小分配
    void* ptr = allocator->malloc(0);
    EXPECT_NE(ptr, nullptr);  // 应该返回一个有效的小内存块
    allocator->free(ptr);
    
    // 测试释放null指针
    allocator->free(nullptr);  // 不应该崩溃
    
    // 测试预取null指针
    EXPECT_FALSE(allocator->prefetchMemory(nullptr, 0));
}

// 测试线程安全性
TEST_F(CUDAUnifiedAllocatorTest, ThreadSafety) {
    const int num_threads = 4;
    const int allocs_per_thread = 10;
    const size_t alloc_size = 1024 * sizeof(int);
    
    auto thread_func = [this, alloc_size, allocs_per_thread]() {
        std::vector<void*> ptrs;
        
        for (int i = 0; i < allocs_per_thread; i++) {
            void* ptr = allocator->malloc(alloc_size);
            EXPECT_NE(ptr, nullptr);
            ptrs.push_back(ptr);
        }
        
        for (auto ptr : ptrs) {
            allocator->free(ptr);
        }
        
        return true;
    };
    
    std::vector<std::future<bool>> futures;
    
    for (int i = 0; i < num_threads; i++) {
        futures.push_back(std::async(std::launch::async, thread_func));
    }
    
    for (auto& f : futures) {
        EXPECT_TRUE(f.get());
    }
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
