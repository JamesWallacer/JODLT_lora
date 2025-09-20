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

#include <NvInferRuntime.h>
#include <cuda_fp16.h>
#include <chrono> // NOLINT
#include <queue>
#include <unordered_map>
#include <vector>

#include "utils/cuda_utils.h"
#include "utils/logger.h"

namespace GryFlux
{
    typedef struct TrtTensor_t
    {
        void *data;
        nvinfer1::Dims shape;
        nvinfer1::DataType dtype;
        nvinfer1::TensorFormat format;
    } TrtTensor;

    class TrtInference
    {
    public:
        TrtInference(const char *model, cudaStream_t stream, bool use_cuda_graph = false, nvinfer1::ILogger::Severity logger_level = nvinfer1::ILogger::Severity::kERROR);

        bool process_graph(); // process inference by cudaGraph
        bool process();

        void warmup(); // warmup the model

        void bindInputBuffer(std::map<std::string, TrtTensor> &binds);
        void bindOutputBuffer(std::map<std::string, TrtTensor> &binds);

        void getInputTensors(std::map<std::string, TrtTensor> &binds);
        void getOutputTensors(std::map<std::string, TrtTensor> &binds);

        ~TrtInference();

    private:
        std::string model_;
        cudaStream_t stream_;
        bool use_cuda_graph_;
        nvinfer1::ILogger::Severity logger_level_;

        std::map<std::string, TrtTensor> input_bindings_;
        std::map<std::string, TrtTensor> output_bindings_;

        ICudaEngine *engine_;
        IExecutionContext *context_;
        cudaGraph_t graph_;
        cudaGraphExec_t graphExec_;
        TLogger logger_;

        cudaError_t cuda_err_;
    };
}
