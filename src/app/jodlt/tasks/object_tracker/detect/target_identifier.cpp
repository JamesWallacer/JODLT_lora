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
#include "target_identifier.h"
#include <fstream>
#include <iostream>

TargetIdentifier::TargetIdentifier(float brightness_threshold, const cv::Mat &transform_matrix) : brightness_threshold_(brightness_threshold), transform_matrix_(transform_matrix)
{
}
std::vector<Bbox> TargetIdentifier::transformBBoxes(const std::vector<Bbox> &gray_bboxes)
{
    std::vector<Bbox> ir_bboxes;

    if (!isCalibrationValid())
    {
        std::cerr << "变换矩阵无效，请先校准图像" << std::endl;
        return ir_bboxes;
    }

    for (const Bbox &bbox : gray_bboxes)
    {
        // 提取边界框的四个角点
        std::vector<cv::Point2f> src_points = {
            cv::Point2f(bbox.x, bbox.y),
            cv::Point2f(bbox.x + bbox.w, bbox.y),
            cv::Point2f(bbox.x + bbox.w, bbox.y + bbox.h),
            cv::Point2f(bbox.x, bbox.y + bbox.h)};

        // 进行透视变换
        std::vector<cv::Point2f> dst_points;
        cv::perspectiveTransform(src_points, dst_points, transform_matrix_);

        // 确定变换后边界框的范围
        float min_x = std::numeric_limits<float>::max();
        float min_y = std::numeric_limits<float>::max();
        float max_x = std::numeric_limits<float>::lowest();
        float max_y = std::numeric_limits<float>::lowest();

        for (const auto &point : dst_points)
        {
            min_x = std::min(min_x, point.x);
            min_y = std::min(min_y, point.y);
            max_x = std::max(max_x, point.x);
            max_y = std::max(max_y, point.y);
        }

        // 创建新的边界框
        Bbox ir_bbox;
        ir_bbox.x = static_cast<uint16_t>(std::max(0.0f, min_x));
        ir_bbox.y = static_cast<uint16_t>(std::max(0.0f, min_y));
        ir_bbox.w = static_cast<uint16_t>(std::max(0.0f, max_x - min_x));
        ir_bbox.h = static_cast<uint16_t>(std::max(0.0f, max_y - min_y));

        // 确保边界框在图像范围内
        if (ir_bbox.x + ir_bbox.w > IR_WIDTH)
        {
            ir_bbox.w = static_cast<uint16_t>(std::max(0, IR_WIDTH - ir_bbox.x));
        }

        if (ir_bbox.y + ir_bbox.h > IR_HEIGHT)
        {
            ir_bbox.h = static_cast<uint16_t>(std::max(0, IR_HEIGHT - ir_bbox.y));
        }

        if (ir_bbox.w > 0 && ir_bbox.h > 0)
        {
            ir_bboxes.push_back(ir_bbox);
        }
    }

    return ir_bboxes;
}

std::vector<ObjectInfo> TargetIdentifier::identifyTargets(const cv::Mat &gray_img, const cv::Mat &ir_img,
                                                          const std::vector<ObjectInfo> &gray_objects)
{
    // 将灰度图中的边界框变换到红外图像中
    std::vector<ObjectInfo> target_infos = gray_objects; // 复制原始目标信息
    std::vector<Bbox> gray_bboxes;
    for (const auto &obj : gray_objects)
    {
        gray_bboxes.push_back(obj.rect);
    }
    std::vector<Bbox> ir_bboxes = transformBBoxes(gray_bboxes);

    // 对每个变换后的边界框进行敌我识别
    for (size_t i = 0; i < ir_bboxes.size() && i < target_infos.size(); ++i)
    {
        // 更新目标的边界框为红外图中的位置
        target_infos[i].rect = ir_bboxes[i];

        // 计算边界框内的平均亮度
        float avg_brightness = calculateAverageBrightness(ir_img, ir_bboxes[i]);

        // 基于亮度阈值判断敌我
        if (avg_brightness >= brightness_threshold_)
        {
            target_infos[i].label = 4; // 敌方（高亮度）
        }
    }

    return target_infos;
}

float TargetIdentifier::calculateAverageBrightness(const cv::Mat &ir_img, const Bbox &bbox)
{
    // 确保边界框在图像范围内
    int x = std::max(0, static_cast<int>(bbox.x));
    int y = std::max(0, static_cast<int>(bbox.y));
    int width = std::min(static_cast<int>(bbox.w), ir_img.cols - x);
    int height = std::min(static_cast<int>(bbox.h), ir_img.rows - y);

    if (width <= 0 || height <= 0)
    {
        return 0.0f;
    }

    // 提取边界框区域
    cv::Rect roi(x, y, width, height);
    cv::Mat roi_img = ir_img(roi);

    // 计算平均亮度
    cv::Scalar mean_val = cv::mean(roi_img);
    return static_cast<float>(mean_val[0]);
}

bool TargetIdentifier::isCalibrationValid() const
{
    // 检查变换矩阵是否有效
    return !transform_matrix_.empty() && transform_matrix_.rows == 3 && transform_matrix_.cols == 3 &&
           cv::determinant(transform_matrix_) != 0;
}
