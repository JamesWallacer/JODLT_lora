/*************************************************************************************************************************
 * Copyright 2025 WS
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
 * OTHERWISE, ARISING FROM OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *************************************************************************************************************************/

#include "video_reconstructor.h"
#include "utils/logger.h"
#include <filesystem>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace GryFlux
{

VideoReconstructor::VideoReconstructor(const std::string& models_path, const std::string& output_dir)
    : models_path_(models_path), output_dir_(output_dir), reconstructed_count_(0), image_width_(512), image_height_(512)
{
    // 创建输出目录
    std::filesystem::create_directories(output_dir_);
    decoded_images_dir_ = output_dir_ + "/decoded_images";
    std::filesystem::create_directories(decoded_images_dir_);
    
    // 初始化CUDA分配器
    allocator_ = new CUDAUnifiedAllocator();
    cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    
    LOG.info("[VideoReconstructor] VideoReconstructor initialized");
}

VideoReconstructor::~VideoReconstructor()
{
    if (decoder_runner_)
    {
        for (auto& output : decoder_outputs_)
        {
            if (output.second.data)
                allocator_->free(output.second.data);
        }
        delete decoder_runner_;
    }
    
    if (allocator_)
        delete allocator_;
        
    if (stream_)
        cudaStreamDestroy(stream_);
}

void VideoReconstructor::addFrame(const std::string& filename, const std::vector<uint8_t>& encoded_data, 
                                 uint64_t timestamp, int frame_index)
{
    frames_.emplace_back(filename, encoded_data, timestamp, frame_index);
    LOG.debug("[VideoReconstructor] Added frame: {} ({} bytes, timestamp: {})", 
              filename, encoded_data.size(), timestamp);
}

bool VideoReconstructor::initializeDecoder()
{
    try
    {
        // 加载解码器模型
        std::string decoder_model_path = models_path_ + "/decoder.plan";
        if (!std::filesystem::exists(decoder_model_path))
        {
            LOG.error("[VideoReconstructor] Decoder model not found: {}", decoder_model_path);
            return false;
        }
        
        decoder_runner_ = new TrtInference(decoder_model_path.c_str(), stream_, false);
        decoder_runner_->getInputTensors(decoder_inputs_);
        decoder_runner_->getOutputTensors(decoder_outputs_);
        
        // 分配输出缓冲区
        for (auto& output : decoder_outputs_)
        {
            size_t size = shapeToNumElement(output.second.shape) * dataTypeToSize(output.second.dtype);
            output.second.data = allocator_->malloc(size);
        }
        decoder_runner_->bindOutputBuffer(decoder_outputs_);
        
        // 模型热身
        if (!decoder_inputs_.empty())
        {
            auto& first_input = decoder_inputs_.begin()->second;
            void* warm_buffer = allocator_->malloc(shapeToNumElement(first_input.shape) * dataTypeToSize(first_input.dtype));
            first_input.data = warm_buffer;
            decoder_runner_->bindInputBuffer(decoder_inputs_);
            decoder_runner_->process();
            allocator_->free(warm_buffer);
        }
        
        LOG.info("[VideoReconstructor] Decoder initialized successfully");
        return true;
    }
    catch (const std::exception& e)
    {
        LOG.error("[VideoReconstructor] Failed to initialize decoder: {}", e.what());
        return false;
    }
}

bool VideoReconstructor::decodeFrame(const std::vector<uint8_t>& encoded_data, cv::Mat& output_image)
{
    if (!decoder_runner_)
    {
        LOG.error("[VideoReconstructor] Decoder not initialized");
        return false;
    }
    
    try
    {
        // 将编码数据复制到输入张量
        if (decoder_inputs_.empty())
        {
            LOG.error("[VideoReconstructor] No input tensors found");
            return false;
        }
        
        auto& input_tensor = decoder_inputs_.begin()->second;
        size_t expected_size = shapeToNumElement(input_tensor.shape) * dataTypeToSize(input_tensor.dtype);
        
        if (encoded_data.size() != expected_size)
        {
            LOG.warn("[VideoReconstructor] Encoded data size mismatch: expected {}, got {}", 
                     expected_size, encoded_data.size());
            return false;
        }
        
        // 复制数据到GPU
        cudaMemcpyAsync(input_tensor.data, encoded_data.data(), encoded_data.size(), 
                       cudaMemcpyHostToDevice, stream_);
        
        // 绑定输入并执行推理
        decoder_runner_->bindInputBuffer(decoder_inputs_);
        decoder_runner_->process();
        cudaStreamSynchronize(stream_);
        
        // 获取输出张量
        auto& output_tensor = decoder_outputs_.begin()->second;
        size_t output_size = shapeToNumElement(output_tensor.shape) * dataTypeToSize(output_tensor.dtype);
        
        // 从GPU复制到CPU
        std::vector<float> output_data(output_size / sizeof(float));
        cudaMemcpyAsync(output_data.data(), output_tensor.data, output_size, 
                       cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        
        // 转换为OpenCV Mat
        // 假设输出格式为 [batch, channels, height, width] 或 [height, width, channels]
        std::vector<int> shape = output_tensor.shape;
        if (shape.size() == 4) // [batch, channels, height, width]
        {
            int channels = shape[1];
            int height = shape[2];
            int width = shape[3];
            
            output_image = cv::Mat(height, width, CV_32FC3);
            memcpy(output_image.data, output_data.data(), output_size);
            
            // 转换数据类型和范围
            output_image.convertTo(output_image, CV_8UC3, 255.0);
            cv::cvtColor(output_image, output_image, cv::COLOR_RGB2BGR);
        }
        else if (shape.size() == 3) // [height, width, channels]
        {
            int height = shape[0];
            int width = shape[1];
            int channels = shape[2];
            
            output_image = cv::Mat(height, width, CV_32FC3);
            memcpy(output_image.data, output_data.data(), output_size);
            
            // 转换数据类型和范围
            output_image.convertTo(output_image, CV_8UC3, 255.0);
            cv::cvtColor(output_image, output_image, cv::COLOR_RGB2BGR);
        }
        else
        {
            LOG.error("[VideoReconstructor] Unsupported output tensor shape");
            return false;
        }
        
        return true;
    }
    catch (const std::exception& e)
    {
        LOG.error("[VideoReconstructor] Failed to decode frame: {}", e.what());
        return false;
    }
}

void VideoReconstructor::sortFramesByTimestamp()
{
    std::sort(frames_.begin(), frames_.end(), 
              [](const FrameData& a, const FrameData& b) {
                  return a.timestamp < b.timestamp;
              });
    LOG.info("[VideoReconstructor] Sorted {} frames by timestamp", frames_.size());
}

bool VideoReconstructor::saveDecodedImage(const cv::Mat& image, int frame_index)
{
    std::stringstream ss;
    ss << decoded_images_dir_ << "/frame_" << std::setfill('0') << std::setw(6) << frame_index << ".png";
    std::string filename = ss.str();
    
    return cv::imwrite(filename, image);
}

bool VideoReconstructor::reconstructFrames()
{
    if (frames_.empty())
    {
        LOG.warn("[VideoReconstructor] No frames to reconstruct");
        return false;
    }
    
    // 初始化解码器
    if (!initializeDecoder())
    {
        LOG.error("[VideoReconstructor] Failed to initialize decoder");
        return false;
    }
    
    // 按时间戳排序
    sortFramesByTimestamp();
    
    LOG.info("[VideoReconstructor] Starting reconstruction of {} frames", frames_.size());
    
    reconstructed_count_ = 0;
    for (size_t i = 0; i < frames_.size(); ++i)
    {
        const auto& frame = frames_[i];
        cv::Mat decoded_image;
        
        if (decodeFrame(frame.encoded_data, decoded_image))
        {
            if (saveDecodedImage(decoded_image, frame.frame_index))
            {
                reconstructed_count_++;
                if (reconstructed_count_ % 10 == 0)
                {
                    LOG.info("[VideoReconstructor] Reconstructed {}/{} frames", 
                             reconstructed_count_, frames_.size());
                }
            }
            else
            {
                LOG.warn("[VideoReconstructor] Failed to save frame {}", frame.frame_index);
            }
        }
        else
        {
            LOG.warn("[VideoReconstructor] Failed to decode frame {}", frame.frame_index);
        }
    }
    
    LOG.info("[VideoReconstructor] Reconstruction completed: {}/{} frames", 
             reconstructed_count_, frames_.size());
    
    return reconstructed_count_ > 0;
}

bool VideoReconstructor::generateVideo(const std::string& output_video_path, int fps)
{
    if (reconstructed_count_ == 0)
    {
        LOG.error("[VideoReconstructor] No reconstructed frames available");
        return false;
    }
    
    // 获取第一张图片的尺寸
    std::string first_image_path = decoded_images_dir_ + "/frame_000000.png";
    if (!std::filesystem::exists(first_image_path))
    {
        LOG.error("[VideoReconstructor] First decoded image not found: {}", first_image_path);
        return false;
    }
    
    cv::Mat first_image = cv::imread(first_image_path);
    if (first_image.empty())
    {
        LOG.error("[VideoReconstructor] Failed to read first image");
        return false;
    }
    
    cv::Size frame_size = first_image.size();
    
    // 创建视频写入器
    cv::VideoWriter writer(output_video_path, cv::VideoWriter::fourcc('M', 'P', '4', 'V'), 
                          fps, frame_size);
    if (!writer.isOpened())
    {
        LOG.error("[VideoReconstructor] Failed to create video writer for: {}", output_video_path);
        return false;
    }
    
    LOG.info("[VideoReconstructor] Creating video: {}x{} @ {}fps", 
             frame_size.width, frame_size.height, fps);
    
    // 按顺序写入所有帧
    int written_frames = 0;
    for (const auto& frame : frames_)
    {
        std::stringstream ss;
        ss << decoded_images_dir_ << "/frame_" << std::setfill('0') << std::setw(6) << frame.frame_index << ".png";
        std::string image_path = ss.str();
        
        if (std::filesystem::exists(image_path))
        {
            cv::Mat image = cv::imread(image_path);
            if (!image.empty())
            {
                writer.write(image);
                written_frames++;
            }
        }
    }
    
    writer.release();
    
    LOG.info("[VideoReconstructor] Video generation completed: {} frames written to {}", 
             written_frames, output_video_path);
    
    return written_frames > 0;
}

} // namespace GryFlux

