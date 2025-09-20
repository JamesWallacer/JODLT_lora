/*************************************************************************************************************************
 * Copyright 2025 Grifcc&Kylin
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
#include "preprocess.h"
#include <stdio.h>

// 每个线程块的大小
#define BLOCK_SIZE_X 16
#define BLOCK_SIZE_Y 16

__global__ void Split_Quant(
    const uint8_t *input, // 输入大图
    int8_t *output,         // 输出子图
    int size,             // 子图大小
    int width,            // 原图宽度
    int height,           // 原图高度
    int quad)             // 象限号(0-3): 0左上, 1右上, 2左下, 3右下
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= height * width)
        return;

    int y = idx / size; // 子图中的行
    int x = idx % size; // 子图中的列

    // 根据象限号确定在原图中的偏移
    int src_offset_x = (quad % 2 == 1) ? (width - size) : 0;
    int src_offset_y = (quad / 2 == 1) ? (height - size) : 0;

    // 计算原图中的索引
    int src_idx = (src_offset_y + y) * width + (src_offset_x + x);

    // 计算输出索引 - 将不同象限的子图存储到连续内存中
    int dst_idx = quad * size * size + y * size + x;

    // 量化并写入输出
    // output[dst_idx] = static_cast<int8_t>(static_cast<float>(input[src_idx])/ static_cast<float>(2.0));
    output[dst_idx] = input[src_idx] / 2;
}

void Split_Quant_launch(
    const uint8_t *input,
    int8_t *output,
    int height,
    int width,
    int size,
    int quad,
    cudaStream_t stream)
{
    dim3 block_size(256);
    dim3 grid_size((size * size + block_size.x - 1) / block_size.x);
    Split_Quant<<<grid_size, block_size, 0, stream>>>(input, output, size, width, height, quad);
}
