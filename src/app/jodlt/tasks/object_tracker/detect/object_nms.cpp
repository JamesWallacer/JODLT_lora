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
#include "object_nms.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <numeric>

std::vector<ObjectInfo> applyNMS(const std::vector<ObjectInfo>& objects, float iouThreshold) {
    if (objects.empty()) {
        return {};
    }
    
    // 按照概率降序排序所有检测框
    std::vector<size_t> indices(objects.size());
    std::iota(indices.begin(), indices.end(), 0); // 填充0, 1, 2, ...
    
    std::sort(indices.begin(), indices.end(), [&objects](size_t i1, size_t i2) {
        return objects[i1].prob > objects[i2].prob;
    });
    
    std::vector<bool> keep(objects.size(), true);
    
    // NMS 处理
    for (size_t i = 0; i < indices.size(); ++i) {
        if (!keep[indices[i]]) {
            continue;
        }
        
        const auto& bbox1 = objects[indices[i]].rect;
        float area1 = bbox1.w * bbox1.h;
        
        // 与剩余的所有框进行比较
        for (size_t j = i + 1; j < indices.size(); ++j) {
            if (!keep[indices[j]]) {
                continue;
            }
            
            const auto& bbox2 = objects[indices[j]].rect;
            
            // 只考虑同一类别的框
            if (objects[indices[i]].label != objects[indices[j]].label) {
                continue;
            }
            
            float iou = calculateIoU(bbox1, bbox2);
            if (iou > iouThreshold) {
                keep[indices[j]] = false;
            }
            else {
                // 添加额外检查：判断一个框是否几乎完全被另一个框包含
                // 计算两个框的面积
                float area2 = bbox2.w * bbox2.h;
                
                // 计算交集区域
                float x1 = std::max(bbox1.x, bbox2.x);
                float y1 = std::max(bbox1.y, bbox2.y);
                float x2 = std::min(bbox1.x + bbox1.w, bbox2.x + bbox2.w);
                float y2 = std::min(bbox1.y + bbox1.h, bbox2.y + bbox2.h);
                
                // 如果有交集
                if (x2 > x1 && y2 > y1) {
                    float intersectionArea = (x2 - x1) * (y2 - y1);
                    
                    // 如果小框的大部分(>85%)被大框包含，则删除小框
                    if (area1 > area2) {
                        // 检查小框(bbox2)是否大部分被包含在大框(bbox1)中
                        if (intersectionArea / area2 > 0.85) {
                            keep[indices[j]] = false;
                        }
                    }
                    else {
                        // 检查小框(bbox1)是否大部分被包含在大框(bbox2)中
                        // 注意：这种情况较为特殊，因为我们是按置信度排序的
                        // 如果高置信度的框(i)大部分被低置信度的框(j)包含，可能是更完整的检测
                        if (intersectionArea / area1 > 0.85) {
                            // 在这种情况下，我们可以选择保留大框而丢弃小框
                            // 但由于我们按置信度排序，这需要特别处理
                            keep[indices[i]] = false;
                            break; // 跳出内循环，不再比较框i
                        }
                    }
                }
            }
        }
    }
    
    // 收集所有保留的检测框
    std::vector<ObjectInfo> result;
    for (size_t i = 0; i < indices.size(); ++i) {
        if (keep[indices[i]]) {
            result.push_back(objects[indices[i]]);
        }
    }
    
    // 第二阶段：再次检查结果中是否有被包含的小框
    bool containmentFound;
    do {
        containmentFound = false;
        for (size_t i = 0; i < result.size(); ++i) {
            for (size_t j = i + 1; j < result.size(); ) {
                // 只处理同类别的框
                if (result[i].label != result[j].label) {
                    ++j;
                    continue;
                }
                
                const auto& bbox1 = result[i].rect;
                const auto& bbox2 = result[j].rect;
                float area1 = bbox1.w * bbox1.h;
                float area2 = bbox2.w * bbox2.h;
                
                // 计算交集
                float x1 = std::max(bbox1.x, bbox2.x);
                float y1 = std::max(bbox1.y, bbox2.y);
                float x2 = std::min(bbox1.x + bbox1.w, bbox2.x + bbox2.w);
                float y2 = std::min(bbox1.y + bbox1.h, bbox2.y + bbox2.h);
                
                if (x2 > x1 && y2 > y1) {
                    float intersectionArea = (x2 - x1) * (y2 - y1);
                    
                    // 检查小框是否大部分被大框包含
                    if (area1 > area2) {
                        if (intersectionArea / area2 > 0.85) {
                            // 小框被大框包含，移除小框
                            result.erase(result.begin() + j);
                            containmentFound = true;
                            continue; // 不增加j，因为已经删除了元素
                        }
                    } 
                    else {
                        if (intersectionArea / area1 > 0.85) {
                            // 大框包含小框，根据置信度决定保留哪个
                            if (result[j].prob > result[i].prob) {
                                // 如果j的置信度更高，交换i和j，然后删除j(现在是原来的i)
                                std::swap(result[i], result[j]);
                            }
                            result.erase(result.begin() + j);
                            containmentFound = true;
                            continue;
                        }
                    }
                }
                ++j;
            }
        }
    } while (containmentFound);
    
    return result;
}

// 计算两个边界框的IoU (交并比)
float calculateIoU(const Bbox& box1, const Bbox& box2) {
    // 计算交集区域
    float x1 = std::max(box1.x, box2.x);
    float y1 = std::max(box1.y, box2.y);
    float x2 = std::min(box1.x + box1.w, box2.x + box2.w);
    float y2 = std::min(box1.y + box1.h, box2.y + box2.h);
    
    // 无交集
    if (x2 < x1 || y2 < y1) {
        return 0.0f;
    }
    
    float intersectionArea = (x2 - x1) * (y2 - y1);
    float box1Area = box1.w * box1.h;
    float box2Area = box2.w * box2.h;
    float unionArea = box1Area + box2Area - intersectionArea;
    
    return intersectionArea / unionArea;
}
