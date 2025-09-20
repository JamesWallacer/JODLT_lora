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
/*************************************************************************************************************************
 * 线程安全的CUDA统一内存分配器 - 针对AGX Orin优化
 *************************************************************************************************************************/
#pragma once

#include <list>
#include <string>
#include <utility>
#include <mutex>
#include <atomic>
#include <unordered_map>
#include <cuda_runtime.h>

#include "utils/logger.h"

// AGX Orin L2 cache line size is 128 bytes
#define GRYFLUX_CUDA_ALIGN 128

// Large memory block threshold (1 MB)
#define LARGE_MEMORY_THRESHOLD (1 * 1024 * 1024)

// Current device ID
static int getCurrentDevice()
{
    int device = 0;
    cudaGetDevice(&device);
    return device;
}

// 检查设备是否支持并发托管访问
static bool supportsConcurrentManagedAccess(int device)
{
    int concurrentManagedAccess = 0;
    cudaDeviceGetAttribute(&concurrentManagedAccess, cudaDevAttrConcurrentManagedAccess, device);
    return concurrentManagedAccess != 0;
}

// 跟踪内存块的元数据
struct UnifiedMemoryBlock
{
    void *original_ptr;              // 原始分配的指针
    size_t size;                     // 分配的大小
    bool is_large;                   // 是否为大内存块
    std::atomic<int> device_id;      // 内存当前所在设备ID
    std::atomic<bool> recently_used; // 最近是否被使用

    // 防止拷贝构造和赋值操作
    UnifiedMemoryBlock() : device_id(0), recently_used(false) {}
    UnifiedMemoryBlock(const UnifiedMemoryBlock &) = delete;
    UnifiedMemoryBlock &operator=(const UnifiedMemoryBlock &) = delete;
};

// 内存块注册表，用于管理和跟踪所有分配的内存
class MemoryRegistry
{
private:
    std::mutex registry_mutex_;
    std::unordered_map<void *, UnifiedMemoryBlock *> memory_blocks_;
    bool supports_prefetch_;

public:
    MemoryRegistry() : supports_prefetch_(false)
    {
        int device = getCurrentDevice();
        supports_prefetch_ = supportsConcurrentManagedAccess(device);
    }

    ~MemoryRegistry()
    {
        std::lock_guard<std::mutex> lock(registry_mutex_);
        memory_blocks_.clear();
    }

    void registerBlock(void *user_ptr, UnifiedMemoryBlock *block)
    {
        std::lock_guard<std::mutex> lock(registry_mutex_);
        memory_blocks_[user_ptr] = block;
    }

    void unregisterBlock(void *user_ptr)
    {
        std::lock_guard<std::mutex> lock(registry_mutex_);
        auto it = memory_blocks_.find(user_ptr);
        if (it != memory_blocks_.end())
        {
            memory_blocks_.erase(it);
        }
    }

    UnifiedMemoryBlock *getBlock(void *user_ptr)
    {
        std::lock_guard<std::mutex> lock(registry_mutex_);
        auto it = memory_blocks_.find(user_ptr);
        if (it != memory_blocks_.end())
        {
            return it->second;
        }
        return nullptr;
    }

    // 只预取大内存块到指定设备
    void prefetchLargeBlocksToDevice(int device_id)
    {
        if (!supports_prefetch_)
        {
            return; // 如果设备不支持prefetch，直接返回
        }

        std::lock_guard<std::mutex> lock(registry_mutex_);
        for (auto &pair : memory_blocks_)
        {
            UnifiedMemoryBlock *block = pair.second;
            if (block->is_large && block->device_id != device_id)
            {
                cudaMemPrefetchAsync(block->original_ptr,
                                     block->size,
                                     device_id);
                block->device_id = device_id;
            }
        }
    }

    bool supportsPrefetch() const
    {
        return supports_prefetch_;
    }
};

// Aligns a pointer to the specified number of bytes
template <typename _Tp>
static inline _Tp *alignPtr(_Tp *ptr, int n = (int)sizeof(_Tp))
{
    return (_Tp *)(((size_t)ptr + n - 1) & -n);
}

// 线程安全的CUDA统一内存分配器
class CUDAUnifiedAllocator
{
private:
    unsigned int size_compare_ratio_; // 0~256
    size_t size_drop_threshold_;
    std::mutex allocator_mutex_;
    std::list<std::pair<size_t, void *>> budgets_;
    std::list<std::pair<size_t, void *>> payouts_;
    MemoryRegistry registry_;
    bool supports_prefetch_;

public:
    CUDAUnifiedAllocator(const unsigned int size_compare_ratio = 192,
                         const size_t size_drop_threshold = 16)
        : size_compare_ratio_(size_compare_ratio),
          size_drop_threshold_(size_drop_threshold)
    {
        int device = getCurrentDevice();
        supports_prefetch_ = supportsConcurrentManagedAccess(device);
        if (!supports_prefetch_)
        {
            LOG.debug("[ALLOCATOR] 当前设备不支持并发托管访问，已禁用prefetch功能");
        }
    }

    ~CUDAUnifiedAllocator()
    {
        clear();
        std::lock_guard<std::mutex> lock(allocator_mutex_);
        if (!this->payouts_.empty())
        {
            LOG.error("[ALLOCATOR] FATAL ERROR! CUDA unified allocator destroyed while memory still in use");
            for (auto &item : payouts_)
            {
                void *ptr = item.second;
                LOG.error("[ALLOCATOR] %p still in use", ptr);
            }
        }
    }

    // 分配内存
    void *malloc(size_t size)
    {
        // 将大小向上取整到CUDA对齐边界
        size = (size + GRYFLUX_CUDA_ALIGN - 1) & ~(GRYFLUX_CUDA_ALIGN - 1);

        void *ptr = nullptr;
        bool is_new_allocation = false;

        {
            std::lock_guard<std::mutex> lock(allocator_mutex_);

            // 尝试从内存池中查找合适大小的内存块
            auto it = budgets_.begin();
            auto it_max = budgets_.begin();
            auto it_min = budgets_.begin();

            for (; it != budgets_.end(); ++it)
            {
                size_t bs = it->first;

                // 大小适合且在可接受比率范围内
                if (bs >= size && ((bs * size_compare_ratio_) >> 8) <= size)
                {
                    ptr = it->second;
                    budgets_.erase(it);
                    payouts_.push_back(std::make_pair(bs, ptr));

                    // 更新内存块元数据
                    UnifiedMemoryBlock *block = registry_.getBlock(ptr);
                    if (block)
                    {
                        block->recently_used = true;
                        LOG.trace("[ALLOCATOR] Reuse CUDA unified memory %p, size is %zu", ptr, bs);
                    }
                    return ptr;
                }

                if (it != budgets_.end())
                {
                    if (bs < it_min->first)
                        it_min = it;
                    if (bs > it_max->first)
                        it_max = it;
                }
            }

            // 如果内存池已满，释放一些内存块
            if (!budgets_.empty() && budgets_.size() >= size_drop_threshold_)
            {
                if (it_max->first < size)
                {
                    // 释放最小的内存块
                    ptr = it_min->second;
                    UnifiedMemoryBlock *block = registry_.getBlock(ptr);
                    if (block)
                    {
                        registry_.unregisterBlock(ptr);
                        cudaFreeHost(block->original_ptr);
                        delete block;
                    }
                    budgets_.erase(it_min);
                }
                else if (it_min->first > size)
                {
                    // 释放最大的内存块
                    ptr = it_max->second;
                    UnifiedMemoryBlock *block = registry_.getBlock(ptr);
                    if (block)
                    {
                        registry_.unregisterBlock(ptr);
                        cudaFreeHost(block->original_ptr);
                        delete block;
                    }
                    budgets_.erase(it_max);
                }
            }

            // 需要分配新内存
            is_new_allocation = true;
        }

        // 分配过程不需要锁住整个分配器
        if (is_new_allocation)
        {
            // 分配新内存
            ptr = allocateUnifiedMemory(size);

            if (ptr)
            {
                std::lock_guard<std::mutex> lock(allocator_mutex_);
                payouts_.push_back(std::make_pair(size, ptr));
            }
        }

        return ptr;
    }

    // 释放内存
    void free(void *ptr)
    {
        if (!ptr)
            return;

        bool found = false;
        size_t size = 0;

        {
            std::lock_guard<std::mutex> lock(allocator_mutex_);

            // 查找内存块
            auto it = payouts_.begin();
            for (; it != payouts_.end(); ++it)
            {
                if (it->second == ptr)
                {
                    size = it->first;
                    payouts_.erase(it);
                    found = true;
                    break;
                }
            }

            if (found)
            {
                // 检查是否为大内存块
                UnifiedMemoryBlock *block = registry_.getBlock(ptr);
                if (block)
                {
                    // 非常大的内存块直接释放，不放入内存池
                    if (size > LARGE_MEMORY_THRESHOLD * 2)
                    {
                        registry_.unregisterBlock(ptr);
                        cudaFreeHost(block->original_ptr);
                        delete block;
                    }
                    else
                    {
                        // 其他内存块放回内存池
                        block->recently_used = false;
                        budgets_.push_back(std::make_pair(size, ptr));
                        LOG.trace("[ALLOCATOR] Recycle CUDA unified memory %p, size is %zu", ptr, size);
                    }
                }
                return;
            }
        }

        if (!found)
        {
            LOG.error("[ALLOCATOR] FATAL ERROR! CUDA unified allocator get wild pointer %p", ptr);
            // 尝试直接释放
            UnifiedMemoryBlock *block = registry_.getBlock(ptr);
            if (block)
            {
                registry_.unregisterBlock(ptr);
                cudaFreeHost(block->original_ptr);
                delete block;
            }
        }
    }

    // 清空内存池
    void clear()
    {
        std::lock_guard<std::mutex> lock(allocator_mutex_);
        for (auto &item : budgets_)
        {
            void *ptr = item.second;
            UnifiedMemoryBlock *block = registry_.getBlock(ptr);
            if (block)
            {
                registry_.unregisterBlock(ptr);
                cudaFreeHost(block->original_ptr);
                delete block;
            }
        }
        budgets_.clear();
    }

    // 预取单个内存块到指定设备
    bool prefetchMemory(void *ptr, int device_id)
    {
        if (!ptr || !supports_prefetch_)
            return false;

        UnifiedMemoryBlock *block = registry_.getBlock(ptr);
        if (block)
        {
            // 避免重复预取到同一设备
            int current_device = block->device_id.load();
            if (current_device != device_id)
            {
                cudaError_t status = cudaMemPrefetchAsync(
                    block->original_ptr,
                    block->size,
                    device_id);

                if (status == cudaSuccess)
                {
                    block->device_id = device_id;
                    return true;
                }
                else
                {
                    LOG.error("[ALLOCATOR] Failed to prefetch memory %p: %s", ptr, cudaGetErrorString(status));
                }
            }
        }
        return false;
    }

    // 预取所有大内存块到GPU
    void prefetchLargeBlocksToDevice(int device_id)
    {
        if (supports_prefetch_)
        {
            registry_.prefetchLargeBlocksToDevice(device_id);
        }
    }

    // 预取所有大内存块到CPU
    void prefetchLargeBlocksToCPU()
    {
        if (supports_prefetch_)
        {
            registry_.prefetchLargeBlocksToDevice(cudaCpuDeviceId);
        }
    }

private:
    // 分配统一内存并注册
    void *allocateUnifiedMemory(size_t size)
    {
        void *original_ptr = nullptr;

        // 分配额外空间用于元数据和对齐
        size_t allocation_size = size + sizeof(UnifiedMemoryBlock) + GRYFLUX_CUDA_ALIGN;

        // 分配统一内存
        cudaError_t status = cudaMallocHost(&original_ptr, allocation_size);
        if (status != cudaSuccess)
        {
            LOG.error("[ALLOCATOR] CUDA unified memory allocation failed: %s", cudaGetErrorString(status));
            return nullptr;
        }

        // 计算对齐的用户指针位置
        void *user_ptr = alignPtr((unsigned char *)original_ptr + sizeof(UnifiedMemoryBlock), GRYFLUX_CUDA_ALIGN);

        // 创建并初始化元数据
        UnifiedMemoryBlock *block = new UnifiedMemoryBlock;
        block->original_ptr = original_ptr;
        block->size = allocation_size;
        block->is_large = (size >= LARGE_MEMORY_THRESHOLD);
        block->device_id.store(getCurrentDevice());
        block->recently_used.store(true);

        // 在内存中初始化元数据（不使用赋值运算符）
        UnifiedMemoryBlock *metadata_location = (UnifiedMemoryBlock *)((unsigned char *)user_ptr - sizeof(UnifiedMemoryBlock));
        metadata_location->original_ptr = original_ptr;
        metadata_location->size = allocation_size;
        metadata_location->is_large = (size >= LARGE_MEMORY_THRESHOLD);
        metadata_location->device_id.store(getCurrentDevice());
        metadata_location->recently_used.store(true);

        registry_.registerBlock(user_ptr, block);

        // 对大内存块预取到当前设备
        if (block->is_large && supports_prefetch_)
        {
            cudaMemPrefetchAsync(original_ptr, allocation_size, getCurrentDevice());
        }

        return user_ptr;
    }
};
