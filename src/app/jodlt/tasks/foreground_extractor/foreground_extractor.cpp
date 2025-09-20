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
#include "foreground_extractor.h"
#include "utils/logger.h"

namespace GryFlux
{
    std::shared_ptr<DataObject> ForegroundExtractor::process(const std::vector<std::shared_ptr<DataObject>> &inputs)
    {
        if (inputs.size() < 3)
            return nullptr;

        // inputs[0]:目标检测结果
        // inputs[1]:xfeat结果
        // inputs[2]:压缩图像
        auto bboxRes = std::dynamic_pointer_cast<DataPackage>(inputs[0]);
        auto homographyRes = std::dynamic_pointer_cast<DataPackage>(inputs[1]);
        auto compressImageRes = std::dynamic_pointer_cast<DataPackage>(inputs[2]);

        // 默认输出结果向第一个输入对齐
        auto result = std::dynamic_pointer_cast<DataPackage>(inputs[0]);

        if (!bboxRes || !homographyRes || !compressImageRes)
        {
            return nullptr;
        }

        // 获取H矩阵
        cv::Mat_<float> H_prev2next(3, 3);
        Homography homography = homographyRes->get_homography();
        for (int i = 0; i < 9; ++i)
        {
            H_prev2next(i / 3, i % 3) = homography.h[i];
        }

        // 获取图像的bbox信息
        // uint8_t obj_num = bboxRes->get_obj_num();
        std::vector<ObjectInfo> obj_info = bboxRes->get_object_info();

        std::vector<Bbox> rects;
        std::transform(obj_info.begin(), obj_info.end(), std::back_inserter(rects),
                       [](const ObjectInfo &obj)
                       { return obj.rect; });

        // 根据是否是关键帧模式来决定如何处理
        if (is_key_frame_mode_)
        {
            // 关键帧模式
            // 对于关键帧，直接设置不用提取；非关键帧结合两次的bbox进行提取
            if (homographyRes->is_keyframe())
            {
                prev_image_obj_bbox_ = rects;
                LOG.debug("buffer_size1: %d", result->get_foreground_length());
                return result;
            }
            else
            {
                next_image_obj_bbox_ = rects;
            }
        }
        else
        {
            // 非关键帧模式
            // 对于关键帧，直接设置不用提取；非关键帧结合两次的bbox进行提取
            if (homographyRes->is_keyframe())
            {
                next_image_obj_bbox_ = rects;
                LOG.debug("buffer_size2: %d", result->get_foreground_length());
                return result;
            }
            else
            {
                prev_image_obj_bbox_ = next_image_obj_bbox_;
                next_image_obj_bbox_ = rects;
            }
        }

        // 如果前一帧目标框不为空，变换前一帧的bbox
        std::vector<Bbox> transformed_bbox;
        if (!prev_image_obj_bbox_.empty())
        {
            transformed_bbox.reserve(prev_image_obj_bbox_.size());
            for (auto &box : prev_image_obj_bbox_)
            {
                // 剔除超出区域的bbox
                Bbox transformed_box = get_transformed_points(box, H_prev2next, 1280, 1080);
                if (!(transformed_box.x == 0 && transformed_box.y == 0 && transformed_box.w == 0 && transformed_box.h == 0))
                {
                    transformed_bbox.push_back(transformed_box);
                }
            }
        }

        // 合并前一帧变换后的bbox和当前帧的bbox
        std::vector<Bbox> combined_bbox = transformed_bbox;
        combined_bbox.insert(combined_bbox.end(), rects.begin(), rects.end());

        // 如果合并后全部的bbox为空，直接返回
        if (combined_bbox.empty())
        {
            return result;
        }

        // 前景提取
        size_t buffer_size = 0;

        // 获取当前图像的编码
        std::unique_ptr<uint8_t[]> buffer = create_buffer_from_bbox(compressImageRes->get_imgcode(), combined_bbox, buffer_size);

        result->set_foreground(buffer.get(), buffer_size);
        LOG.debug("buffer_size0: %d", buffer_size);

        return result;
    }

    Bbox ForegroundExtractor::get_transformed_points(Bbox &box, const cv::Mat &homography, int img_width, int img_height)
    {
        // 获取四个点的坐标
        int x_center = box.x + box.w / 2;
        int y_center = box.y + box.h / 2;

        std::vector<cv::Point2f> points = {
            cv::Point2f(x_center - box.w / 2.0f, y_center - box.h / 2.0f),
            cv::Point2f(x_center + box.w / 2.0f, y_center - box.h / 2.0f),
            cv::Point2f(x_center - box.w / 2.0f, y_center + box.h / 2.0f),
            cv::Point2f(x_center + box.w / 2.0f, y_center + box.h / 2.0f)};

        std::vector<cv::Point2f> transformed_points(4);
        cv::perspectiveTransform(points, transformed_points, homography);

        float min_x = std::floor(transformed_points[0].x);
        float min_y = std::floor(transformed_points[0].y);
        float max_x = std::ceil(transformed_points[0].x);
        float max_y = std::ceil(transformed_points[0].y);

        // 外接矩形
        for (const auto &point : transformed_points)
        {
            min_x = std::min(min_x, std::floor(point.x));
            min_y = std::min(min_y, std::floor(point.y));
            max_x = std::max(max_x, std::ceil(point.x));
            max_y = std::max(max_y, std::ceil(point.y));
        }

        // 完全超出图像范围，不要
        float img_width_f = static_cast<float>(img_width);
        float img_height_f = static_cast<float>(img_height);

        if (max_x < 0.0f || max_y < 0.0f || min_x >= img_width_f || min_y >= img_height_f)
        {
            return Bbox{0, 0, 0, 0};
        }

        // 部分超出图像范围，裁剪
        min_x = std::max(0.0f, min_x);
        min_y = std::max(0.0f, min_y);
        max_x = std::min(static_cast<float>(img_width), max_x);
        max_y = std::min(static_cast<float>(img_height), max_y);

        uint16_t min_x_16 = static_cast<uint16_t>(std::floor(min_x / 8.0) * 8);
        uint16_t min_y_16 = static_cast<uint16_t>(std::floor(min_y / 8.0) * 8);
        uint16_t max_x_16 = static_cast<uint16_t>(std::ceil(max_x / 8.0) * 8);
        uint16_t max_y_16 = static_cast<uint16_t>(std::ceil(max_y / 8.0) * 8);

        // 将计算得到的最小值和最大值包装成 Bbox 结构体返回
        Bbox transformed_bbox;
        transformed_bbox.x = min_x_16;
        transformed_bbox.y = min_y_16;
        transformed_bbox.w = (max_x_16 > min_x_16) ? (max_x_16 - min_x_16) : 0;
        transformed_bbox.h = (max_y_16 > min_y_16) ? (max_y_16 - min_y_16) : 0;

        return transformed_bbox;
    }

    std::unique_ptr<uint8_t[]> ForegroundExtractor::create_buffer_from_bbox(const void *code_buffer, std::vector<Bbox> &bbox_list, size_t &buffer_size)
    {
        // 将输入的 img_buffer 转换为 cv::Mat
        cv::Mat image(code_height_, code_width_, CV_8UC1, const_cast<void *>(code_buffer));
        // 计算总的字节数
        size_t total_size = 0;
        for (auto &box : bbox_list)
        {
            box.x /= 8;
            box.y /= 8;
            box.w /= 8;
            box.h /= 8;

            if (box.x + box.w > code_width_)
            {
                box.w = code_width_ - box.x;
            }
            if (box.y + box.h > code_height_)
            {
                box.h = code_height_ - box.y;
            }

            box.w = std::max(box.w, static_cast<uint16_t>(1));
            box.h = std::max(box.h, static_cast<uint16_t>(1));

            total_size += box.w * box.h;
        }

        // 创建一个缓冲区，大小为total_size
        std::unique_ptr<uint8_t[]> buffer = std::make_unique<uint8_t[]>(total_size);

        LOG.trace("Bounding Box List Size: %d", bbox_list.size());

        // 将图像中的像素点存入缓冲区
        size_t index = 0;
        for (auto &box : bbox_list)
        {

            // 向下缩放8倍
            // box.x /= 8;
            // box.y /= 8;
            // box.w /= 8;
            // box.h /= 8;

            // if (box.x + box.w > code_width_)
            // {
            //     box.w = code_width_ - box.x;
            // }
            // if (box.y + box.h > code_height_)
            // {
            //     box.h = code_height_ - box.y;
            // }

            // box.w = std::max(box.w, static_cast<uint16_t>(1));
            // box.h = std::max(box.h, static_cast<uint16_t>(1));

            // 使用 Bbox 中的信息裁剪图像
            cv::Rect rect(box.x, box.y, box.w, box.h);
            try
            {
                cv::Mat cropped = image(rect);
                // Store image data (cropped part)
                for (int row = 0; row < cropped.rows; row++)
                {
                    for (int col = 0; col < cropped.cols; col++)
                    {
                        buffer[index++] = cropped.at<uint8_t>(row, col);
                    }
                }
            }
            catch (const std::exception &e)
            {
                LOG.error("box.x: %d, box.y: %d, box.w: %d, box.h: %d", box.x, box.y, box.w, box.h);
            }
        }

        buffer_size = total_size;
        return buffer;
    }

}
