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
#ifndef TARGET_IDENTIFIER_H
#define TARGET_IDENTIFIER_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <cstdint>
#include "common/package.h"

class TargetIdentifier
{
public:
    // 构造函数
    TargetIdentifier(float brightness_threshold = 180.0f, const cv::Mat &transform_matrix = cv::Mat());

    // 将灰度图中的边界框变换到红外图中
    std::vector<Bbox> transformBBoxes(const std::vector<Bbox> &gray_bboxes);

    // 敌我识别主函数
    std::vector<ObjectInfo> identifyTargets(const cv::Mat &gray_img, const cv::Mat &ir_img,
                                            const std::vector<ObjectInfo> &gray_objects);

    // 设置亮度阈值
    void setBrightnessThreshold(float threshold) { brightness_threshold_ = threshold; }

    // 获取亮度阈值
    float getBrightnessThreshold() const { return brightness_threshold_; }

private:
    // 亮度阈值，用于敌我识别
    float brightness_threshold_;

    // 变换矩阵（从灰度图到红外图）
    cv::Mat transform_matrix_;

    // 计算红外区域的平均亮度
    float calculateAverageBrightness(const cv::Mat &ir_img, const Bbox &bbox);

    // 检查校准矩阵是否有效
    bool isCalibrationValid() const;

    // 原始图像尺寸
    const int GRAY_WIDTH = 1280;
    const int GRAY_HEIGHT = 1080;
    const int IR_WIDTH = 640;
    const int IR_HEIGHT = 512;
};

#endif // TARGET_IDENTIFIER_H
