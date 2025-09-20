/*************************************************************************************************************************
 * Copyright 2023 Xidian114
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
 * documentation files (the “Software”), to deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
 * WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *************************************************************************************************************************/

#pragma once

#include <chrono> // NOLINT
#include <fstream>
#include <vector>
#include <memory>

#include "STrack.h"
#include "cmc/cmc.h"
#include "cmc/ocl_optflow.h"
#include "cmc/optflow.h"
#include "cmc/orb.h"
#include "opencv2/opencv.hpp"
#include "common/package.h"

class BYTETracker
{
public:
    BYTETracker(const float det_thresh, const float track_thresh, const float match_thresh, const int max_time_lost,
                const std::string cmc_method = "none");
    ~BYTETracker();

    std::shared_ptr<DataPackage> process(const std::shared_ptr<DataPackage> &input_data);

    std::vector<STrack> update(const std::vector<ObjectInfo> &objects, const cv::Mat &H = cv::Mat());
    cv::Scalar get_color(int idx);

private:
    std::vector<STrack *> joint_stracks(std::vector<STrack *> &tlista, std::vector<STrack> &tlistb);
    std::vector<STrack> joint_stracks(std::vector<STrack> &tlista, std::vector<STrack> &tlistb);

    std::vector<STrack> sub_stracks(std::vector<STrack> &tlista, std::vector<STrack> &tlistb);
    void remove_duplicate_stracks(std::vector<STrack> &resa, std::vector<STrack> &resb, std::vector<STrack> &stracksa,
                                  std::vector<STrack> &stracksb);

    void linear_assignment(std::vector<std::vector<float>> &cost_matrix, int cost_matrix_size, int cost_matrix_size_size,
                           float thresh, std::vector<std::vector<int>> &matches, std::vector<int> &unmatched_a,
                           std::vector<int> &unmatched_b);
    std::vector<std::vector<float>> iou_distance(std::vector<STrack *> &atracks, std::vector<STrack> &btracks,
                                                 int &dist_size, int &dist_size_size);
    std::vector<std::vector<float>> iou_distance(std::vector<STrack> &atracks, std::vector<STrack> &btracks);
    std::vector<std::vector<float>> ious(std::vector<std::vector<float>> &atlbrs,
                                         std::vector<std::vector<float>> &btlbrs);

    double lapjv(const std::vector<std::vector<float>> &cost, std::vector<int> &rowsol, std::vector<int> &colsol,
                 bool extend_cost = false, float cost_limit = LONG_MAX, bool return_cost = true);

private:
    float det_thresh_;
    float track_thresh_;
    float match_thresh_;
    int frame_id_;
    int max_time_lost_;

    std::vector<STrack> tracked_stracks_;
    std::vector<STrack> lost_stracks_;
    std::vector<STrack> removed_stracks_;
    byte_kalman::KalmanFilter kalman_filter_;

    CMC *cmc_;
};
