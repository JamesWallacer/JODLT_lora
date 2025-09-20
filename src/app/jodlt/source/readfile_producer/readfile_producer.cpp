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

#include "readfile_producer.h"
#include <filesystem>
#include <vector>
#include <algorithm>

namespace GryFlux
{
    void ReadImageProducer::run()
    {
        LOG.info("[ReadImageProducer] Producer start");

        // 获取所有RGB图片路径
        std::vector<std::string> rgb_files;

        try
        {
            // 检查目录是否存在
            if (std::filesystem::exists(image_path_) && std::filesystem::is_directory(image_path_))
            {
                for (const auto &entry : std::filesystem::directory_iterator(image_path_))
                {
                    if (entry.is_regular_file())
                    {
                        std::string ext = entry.path().extension().string();
                        if (ext == ".jpg" || ext == ".png" || ext == ".bmp" || ext == ".jpeg")
                        {
                            rgb_files.push_back(entry.path().string());
                        }
                    }
                }
            }
            else
            {
                LOG.error("[ReadImageProducer] Image directory does not exist: %s", image_path_.c_str());
                this->stop();
                return;
            }
        }
        catch (const std::exception &e)
        {
            LOG.error("[ReadImageProducer] Error scanning image directory: %s", e.what());
            this->stop();
            return;
        }

        // 检查是否有图片
        if (rgb_files.empty())
        {
            LOG.error("[ReadImageProducer] No images found in directory: %s", image_path_.c_str());
            this->stop();
            return;
        }

        // 排序文件名以确保顺序一致
        std::sort(rgb_files.begin(), rgb_files.end());

        LOG.info("[ReadImageProducer] Found %zu images in directory", rgb_files.size());

        // 循环读取图片
        frame_count = 0;
        size_t rgb_index = 0;

        while (running.load())
        {
            auto start_time = std::chrono::high_resolution_clock::now();
            auto input_data = std::make_shared<DataPackage>();
            // 读取RGB图片
            cv::Mat rgb_img = cv::imread(rgb_files[rgb_index]);
            if (rgb_img.empty())
            {
                LOG.error("[ReadImageProducer] Failed to read image: %s", rgb_files[rgb_index].c_str());
                rgb_img = cv::Mat::zeros(1080, 1280, CV_8UC1); // 默认空白图像
            }
            cv::cvtColor(rgb_img, rgb_img, cv::COLOR_BGR2GRAY);
            void *input_buffer;
            input_buffer = allocator->malloc(rgb_img.total() * rgb_img.elemSize());
            cv::Mat rgb_unify_mem = cv::Mat(rgb_img.size(), rgb_img.type(), input_buffer);
            memcpy(rgb_unify_mem.data, rgb_img.data, rgb_img.total() * rgb_img.elemSize());

            // 循环索引
            rgb_index = (rgb_index + 1) % rgb_files.size();

            auto ir_data = allocator->malloc(512 * 640);
            // 设置图像数据
            input_data->set_rgb(rgb_unify_mem);
            input_data->set_ir(cv::Mat(512, 640, CV_8UC1, ir_data)); // IR图像使用默认空白图像
            if (frame_count % 10 == 0)
            {
                input_data->set_keyframe(true);
            }
            else
            {
                input_data->set_keyframe(false);
            }
            // 添加到处理管道
            if (!addData(input_data))
            {
                LOG.error("[ReadImageProducer] Failed to add input data to pipeline");
                break;
            }
            auto end_time = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
            LOG.debug("[ReadImageProducer] Added frame %d to pipeline, took %d ms", frame_count, duration.count());

            frame_count++;
            // 检查是否达到最大帧数
            if (max_frames > 0 && frame_count >= max_frames)
            {
                LOG.info("[ReadImageProducer] Reached maximum frame count: %d", max_frames);
                break;
            }

            // 模拟帧率
            std::this_thread::sleep_for(std::chrono::milliseconds((frame_interval_ms < duration.count()) ? 0 : frame_interval_ms - duration.count()));
        }

        this->stop();
        LOG.info("[ReadImageProducer] Producer finished, processed %d frames", frame_count);
    }
};
