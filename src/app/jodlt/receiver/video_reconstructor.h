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
#pragma once

#include <string>
#include <vector>
#include <map>
#include <memory>
#include <opencv2/opencv.hpp>
#include "utils/tensorrt_inference.h"
#include "utils/cuda_unified_allocator.h"

namespace GryFlux
{

struct FrameData
{
    std::string filename;
    std::vector<uint8_t> encoded_data;
    uint64_t timestamp;
    int frame_index;
    
    FrameData(const std::string& fname, const std::vector<uint8_t>& data, uint64_t ts, int idx)
        : filename(fname), encoded_data(data), timestamp(ts), frame_index(idx) {}
};

class VideoReconstructor
{
public:
    VideoReconstructor(const std::string& models_path, const std::string& output_dir);
    ~VideoReconstructor();
    
    // 添加一帧的编码数据
    void addFrame(const std::string& filename, const std::vector<uint8_t>& encoded_data, uint64_t timestamp, int frame_index);
    
    // 重建所有帧为图像
    bool reconstructFrames();
    
    // 生成视频文件
    bool generateVideo(const std::string& output_video_path, int fps = 30);
    
    // 获取统计信息
    int getTotalFrames() const { return frames_.size(); }
    int getReconstructedFrames() const { return reconstructed_count_; }

private:
    // 初始化VQ-VAE解码器
    bool initializeDecoder();
    
    // 解码单帧
    bool decodeFrame(const std::vector<uint8_t>& encoded_data, cv::Mat& output_image);
    
    // 按时间戳排序帧
    void sortFramesByTimestamp();
    
    // 保存解码后的图像
    bool saveDecodedImage(const cv::Mat& image, int frame_index);

private:
    std::string models_path_;
    std::string output_dir_;
    std::vector<FrameData> frames_;
    
    // VQ-VAE解码器相关
    CUDAUnifiedAllocator* allocator_;
    cudaStream_t stream_;
    TrtInference* decoder_runner_;
    std::map<std::string, TrtTensor> decoder_inputs_;
    std::map<std::string, TrtTensor> decoder_outputs_;
    
    // 统计信息
    int reconstructed_count_;
    int image_width_;
    int image_height_;
    
    // 输出路径
    std::string decoded_images_dir_;
};

} // namespace GryFlux

