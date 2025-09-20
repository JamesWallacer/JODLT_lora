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
#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "utils/logger.h"
#include "common/package.h"

#include "cudla_runner.h"
#include "utils/tensorrt_inference.h"
#include "preprocess.h"

class DetectorInference
{
public:
    DetectorInference(const std::string &dla_model_path, const std::string &trt_model_path, int dla_core, cudaStream_t stream);
    ~DetectorInference();
    void run(const int8_t *input_buffer, const int start_x, const int start_y, std::vector<ObjectInfo> &objects);

private:
    cuDLAContextStandalone *mCuDLACtx = nullptr;
    GryFlux::TrtInference *mCuDACtx = nullptr;
    cudaStream_t mStream;

    void *input_buf_;
    std::vector<void *> dla_output_buf_; // also trt input

    // tensorRT input
    std::map<std::string, GryFlux::TrtTensor> trt_inputs_;

    // tensorRT output
    std::map<std::string, GryFlux::TrtTensor> trt_outputs_;
};
