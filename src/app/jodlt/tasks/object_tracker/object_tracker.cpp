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
#include "object_tracker.h"

namespace GryFlux
{
    ObjectTracker::ObjectTracker(const std::map<std::string, std::string> &models_path,
                                 const float det_thresh,
                                 const float track_thresh,
                                 const float match_thresh,
                                 const int max_time_lost,
                                 const float brightness_threshold,
                                 const cv::Mat &transform_matrix)
    {

        cudaStreamCreateWithFlags(&mStream, cudaStreamNonBlocking);
        mDetectorInference = new DetectorInference(models_path.at("dla"), models_path.at("trt"), 0, mStream);
        mTracker = new BYTETracker(det_thresh, track_thresh, match_thresh, max_time_lost);
        if (brightness_threshold > 0)
        {
            mTargetIdentifier = new TargetIdentifier(brightness_threshold, transform_matrix);
        }
        cudaMallocManaged(&split_buffer, 4 * 704 * 704 * sizeof(int8_t));
    }

    ObjectTracker::~ObjectTracker()
    {
        if (mTargetIdentifier)
        {
            delete mTargetIdentifier;
            mTargetIdentifier = nullptr;
        }
        if (mDetectorInference)
        {
            delete mDetectorInference;
            mDetectorInference = nullptr;
        }
        if (mTracker)
        {
            delete mTracker;
            mTracker = nullptr;
        }
        if (mStream)
        {
            cudaStreamDestroy(mStream);
            mStream = nullptr;
        }
        if (split_buffer)
        {
            cudaFree(split_buffer);
            split_buffer = nullptr;
        }
    }

    std::shared_ptr<DataObject> ObjectTracker::process(const std::vector<std::shared_ptr<DataObject>> &inputs)
    {
        if (inputs.empty())
            return nullptr;

        auto input_data = std::dynamic_pointer_cast<DataPackage>(inputs[0]);
        if (!input_data || input_data->get_rgb().empty())
        {
            return nullptr;
        }
        cv::Mat rgb_image = input_data->get_rgb();
        std::vector<ObjectInfo> objects;
        for (size_t i = 0; i < 4; i++)
        {
            Split_Quant_launch(reinterpret_cast<uint8_t *>(rgb_image.data), reinterpret_cast<int8_t *>(split_buffer), 1080, 1280, 704, i, mStream);
            std::vector<ObjectInfo> quadObjects;
            mDetectorInference->run(reinterpret_cast<int8_t *>(split_buffer) + i * 704 * 704,
                                    offsets[i][0], offsets[i][1], quadObjects);

            objects.insert(objects.end(), quadObjects.begin(), quadObjects.end());
        }
        objects = applyNMS(objects, merge_iouThreshold_);

        // 区分识别
        cv::Mat ir_image = input_data->get_ir();
        if (!input_data->get_ir().empty() && mTargetIdentifier != nullptr)
        {
            objects = mTargetIdentifier->identifyTargets(rgb_image, ir_image, objects);
        }
        // 跟踪
        std::vector<STrack> output_stracks = mTracker->update(objects);

        // 放入输出数据包
        for (size_t i = 0; i < output_stracks.size(); ++i)
        {
            ObjectInfo obj;
            obj.rect.x = static_cast<uint16_t>(output_stracks[i].tlwh[0]);
            obj.rect.y = static_cast<uint16_t>(output_stracks[i].tlwh[1]);
            obj.rect.w = static_cast<uint16_t>(output_stracks[i].tlwh[2]);
            obj.rect.h = static_cast<uint16_t>(output_stracks[i].tlwh[3]);
            obj.prob = output_stracks[i].score;
            obj.label = output_stracks[i].classid;
            obj.tracker_id = output_stracks[i].track_id;
            input_data->push_object_info(obj);
        }
        input_data->set_obj_num(output_stracks.size());

        return input_data;
    }
}
