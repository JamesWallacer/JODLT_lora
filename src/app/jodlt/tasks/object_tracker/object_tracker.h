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

#include "framework/processing_task.h"
#include "framework/thread_pool.h"
#include "common/package.h"
#include "utils/logger.h"

#include "detect/detector_inference.h"
#include "detect/target_identifier.h"
#include "detect/object_nms.h"
#include "track/bytetracker.h"

namespace GryFlux
{
    class ObjectTracker : public ProcessingTask
    {
    public:
        ObjectTracker(const std::map<std::string, std::string> &models_path,
                      const float det_thresh,
                      const float track_thresh,
                      const float match_thresh,
                      const int max_time_lost,
                      const float brightness_threshold,
                      const cv::Mat &transform_matrix);
        ~ObjectTracker();

        // 实现ProcessingTask接口
        std::shared_ptr<DataObject> process(const std::vector<std::shared_ptr<DataObject>> &inputs) override;

    private:
        int offsets[4][2] = {
            {0, 0},                  // 左上
            {1280 - 704, 0},         // 右上
            {0, 1080 - 704},         // 左下
            {1280 - 704, 1080 - 704} // 右下
        };

        DetectorInference  *mDetectorInference  = nullptr;

        BYTETracker *mTracker = nullptr;
        TargetIdentifier *mTargetIdentifier = nullptr;
        cudaStream_t mStream;
        void *split_buffer = nullptr;
        float merge_iouThreshold_ = 0.5f;
    };
}
