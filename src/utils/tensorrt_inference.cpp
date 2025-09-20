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
#include "utils/tensorrt_inference.h"

namespace GryFlux
{
    TrtInference::TrtInference(const char *model, cudaStream_t stream, bool use_cuda_graph, nvinfer1::ILogger::Severity logger_level) : model_(model), stream_(stream), use_cuda_graph_(use_cuda_graph), logger_level_(logger_level)
    {
        // TensorRT logger level
        logger_ = TLogger(logger_level_);
        LOG.trace("[TrtInference] TensorRT: %d.%d.%d.%d", NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH, NV_TENSORRT_BUILD);
        engine_ = InitEngine(model_, logger_);
        if (!engine_)
        {
            throw std::runtime_error("Failed to initialize TensorRT engine.");
        }
        auto profiles = engine_->getNbOptimizationProfiles();
        if (profiles > 1)
        {
            LOG.error("[TrtInference] Engine have optimization profiles: %d, Now can't suport multi-profiles", profiles);
            throw std::runtime_error("Failed to initialize TrtInference.");
        }
        context_ = engine_->createExecutionContext();
        context_->setOptimizationProfile(0);
        for (int i = 0; i < engine_->getNbBindings(); ++i)
        {
            std::string binding_name = engine_->getBindingName(i);
            auto dims = engine_->getTensorShape(binding_name.c_str());
            auto dtype = engine_->getTensorDataType(binding_name.c_str());
            auto format = engine_->getTensorFormat(binding_name.c_str());
            if (engine_->getTensorIOMode(binding_name.c_str()) == nvinfer1::TensorIOMode::kINPUT)
            {
                input_bindings_[binding_name] = TrtTensor{.data = nullptr, .shape = dims, .dtype = dtype, .format = format};
            }
            else if (engine_->getTensorIOMode(binding_name.c_str()) == nvinfer1::TensorIOMode::kOUTPUT)
            {
                output_bindings_[binding_name] = TrtTensor{.data = nullptr, .shape = dims, .dtype = dtype, .format = format};
            }
            else
            {
                LOG.error("[TrtInference] Binding %d: %s - Unknown IO mode", i, binding_name);
            }
            LOG.trace("[TrtInference] Binding %d: %s - Dtype %s - Dimensions: %d %d %d %d", i, binding_name, dataTypeToString(dtype), dims.d[0], dims.d[1], dims.d[2], dims.d[3]);
        }
    }

    void TrtInference::bindInputBuffer(std::map<std::string, TrtTensor> &binds)
    {
        for (auto iter = binds.begin(); iter != binds.end(); ++iter)
        {
            if (input_bindings_.find(iter->first) == input_bindings_.end())
            {
                LOG.error("[TrtInference] Bind output buffer failed: %s not in output bindings", iter->first.c_str());
            }
            input_bindings_[iter->first].data = iter->second.data;
            context_->setInputShape(iter->first.c_str(), iter->second.shape);
            LOG.trace("[TrtInference] Bind input buffer: %s", iter->first.c_str());
            context_->setTensorAddress(iter->first.c_str(), iter->second.data);
        }
    }

    void TrtInference::bindOutputBuffer(std::map<std::string, TrtTensor> &binds)
    {
        for (auto iter = binds.begin(); iter != binds.end(); ++iter)
        {
            if (output_bindings_.find(iter->first) == output_bindings_.end())
            {
                LOG.error("[TrtInference] Bind output buffer failed: %s not in output bindings", iter->first.c_str());
            }
            output_bindings_[iter->first].data = iter->second.data;
            context_->setTensorAddress(iter->first.c_str(), iter->second.data);
        }
    }

    void TrtInference::getInputTensors(std::map<std::string, TrtTensor> &binds)
    {
        binds.clear();
        for (auto iter = input_bindings_.begin(); iter != input_bindings_.end(); ++iter)
        {
            binds[iter->first] = iter->second;
        }
    }

    void TrtInference::getOutputTensors(std::map<std::string, TrtTensor> &binds)
    {
        binds.clear();
        for (auto iter = output_bindings_.begin(); iter != output_bindings_.end(); ++iter)
        {
            binds[iter->first] = iter->second;
        }
    }

    void TrtInference::warmup()
    {
        LOG.trace("[TrtInference] Warmup model...");
        context_->enqueueV3(stream_);
        if (use_cuda_graph_)
        {
            cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal);
            context_->enqueueV3(stream_);
            cudaStreamEndCapture(stream_, &graph_);
            cuda_err_ = cudaGraphInstantiate(&graphExec_, graph_, 0);
            CHECK_CUDA_ERR(cuda_err_, "instantiate graph", "[TrtInference]");
            const int total_iterations = 100;
            for (int j = 0; j < total_iterations; ++j)
            {
                cuda_err_ = cudaGraphLaunch(graphExec_, stream_);
                CHECK_CUDA_ERR(cuda_err_, "cudaGraphLaunch", "[TrtInference]");
            }
        }
        else
        {
            const int total_iterations = 100;
            for (int j = 0; j < total_iterations; ++j)
            {
                context_->enqueueV3(stream_);
            }
        }
        cuda_err_ = cudaStreamSynchronize(stream_);
        CHECK_CUDA_ERR(cuda_err_, "warmup synchronize stream", "[TrtInference]");
    }

    bool TrtInference::process_graph()
    {
        cuda_err_ = cudaGraphLaunch(graphExec_, stream_);
        CHECK_CUDA_ERR(cuda_err_, "cudaGraphLaunch", "[TrtInference]");
        return true;
    }

    bool TrtInference::process()
    {
        context_->enqueueV3(stream_);
        return true;
    }

    TrtInference::~TrtInference()
    {
        if (context_)
        {
            delete context_;
        }
        if (engine_)
        {
            delete engine_;
        }
        if (use_cuda_graph_)
        {
            cudaGraphExecDestroy(graphExec_);
            cudaGraphDestroy(graph_);
        }
    }

}
