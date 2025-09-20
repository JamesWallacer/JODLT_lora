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
#include "bytetracker.h"

BYTETracker::BYTETracker(const float det_thresh,
                         const float track_thresh,
                         const float match_thresh,
                         const int max_time_lost,
                         const std::string cmc_method) : det_thresh_(det_thresh),
                                                         track_thresh_(track_thresh),
                                                         match_thresh_(match_thresh),
                                                         frame_id_(0),
                                                         max_time_lost_(max_time_lost),
                                                         cmc_(nullptr)
{
  // MLOG_DEBUG("Init ByteTrack!\n");
  if (cmc_method == "orb")
  {
    cmc_ = new ORB();
  }
  else if (cmc_method == "optflow")
  {
    cmc_ = new Optflow();
  }
  else if (cmc_method == "ocl_optflow")
  {
    cmc_ = new OclOptflow();
  }
}

BYTETracker::~BYTETracker()
{
  // MLOG_DEBUG(__PRETTY_FUNCTION__);
  delete cmc_;
}

std::shared_ptr<DataPackage> BYTETracker::process(const std::shared_ptr<DataPackage> &input_data)
{
  if (!input_data || input_data->get_rgb().empty())
  {
    return input_data;
  }

  cv::Mat warp;
  std::vector<ObjectInfo> objects = input_data->get_object_info();

  if (cmc_)
  {
    cv::Mat src_frame = input_data->get_rgb();
    float scale = 1.0; // Assuming resized frame is the same as rgb in DataPackage
    warp = cmc_->apply(src_frame, objects, scale);

    std::vector<STrack> output_stracks = this->update(objects, warp);
    // Update the tracking IDs in the objects
    for (size_t i = 0; i < output_stracks.size() && i < objects.size(); ++i)
    {
      ObjectInfo obj = objects[i];
      obj.tracker_id = output_stracks[i].track_id;
      // Update other fields if needed
      objects[i] = obj;
    }
  }
  else
  {
    std::vector<STrack> output_stracks = this->update(objects);
    // Update the tracking IDs in the objects
    for (size_t i = 0; i < output_stracks.size() && i < objects.size(); ++i)
    {
      ObjectInfo obj = objects[i];
      obj.tracker_id = output_stracks[i].track_id;
      // Update other fields if needed
      objects[i] = obj;
    }
  }

  // Clear and update the object info
  input_data->set_obj_num(objects.size());
  // printf("tracker id: %d\n", objects[0].tracker_id);

  // We need to clear existing objects and add the updated ones
  // For this, we might need a method to clear objects in DataPackage
  // Since it's not available, we'll assume the setter methods handle this correctly
  for (const auto &obj : objects)
  {
    input_data->push_object_info(obj);
  }

  return input_data;
}

std::vector<STrack> BYTETracker::update(const std::vector<ObjectInfo> &objects, const cv::Mat &H)
{
  ////////////////// Step 1: Get detections //////////////////
  this->frame_id_++;
  std::vector<STrack> activated_stracks;
  std::vector<STrack> refind_stracks;
  std::vector<STrack> removed_stracks;
  std::vector<STrack> lost_stracks;
  std::vector<STrack> detections;
  std::vector<STrack> detections_low;

  std::vector<STrack> detections_cp;
  std::vector<STrack> tracked_stracks_swap;
  std::vector<STrack> resa, resb;
  std::vector<STrack> output_stracks;

  std::vector<STrack *> unconfirmed;
  std::vector<STrack *> tracked_stracks;
  std::vector<STrack *> strack_pool;
  std::vector<STrack *> r_tracked_stracks;

  if (objects.size() > 0)
  {
    for (int i = 0; i < objects.size(); i++)
    {
      std::vector<float> tlbr_;
      tlbr_.resize(4);
      tlbr_[0] = objects[i].rect.x;
      tlbr_[1] = objects[i].rect.y;
      tlbr_[2] = objects[i].rect.x + objects[i].rect.w; // Changed from width to w
      tlbr_[3] = objects[i].rect.y + objects[i].rect.h; // Changed from height to h

      float score = objects[i].prob;
      STrack strack(STrack::tlbr_to_tlwh(tlbr_), score, objects[i].label);
      if (score >= track_thresh_)
      {
        detections.push_back(strack);
      }
      else if (score >= 0.1)
      {
        detections_low.push_back(strack);
      }
    }
  }

  // Add newly detected tracklets to tracked_stracks
  for (int i = 0; i < this->tracked_stracks_.size(); i++)
  {
    if (!this->tracked_stracks_[i].is_activated)
      unconfirmed.push_back(&this->tracked_stracks_[i]);
    else
      tracked_stracks.push_back(&this->tracked_stracks_[i]);
  }

  ////////////////// Step 2: First association, with IoU //////////////////
  strack_pool = joint_stracks(tracked_stracks, this->lost_stracks_);
  STrack::multi_predict(strack_pool, this->kalman_filter_);

  if (!H.empty())
  {
    // Fix camera motion
    STrack::multi_gmc(strack_pool, H);
    STrack::multi_gmc(unconfirmed, H);
  }

  std::vector<std::vector<float>> dists;
  int dist_size = 0, dist_size_size = 0;
  dists = iou_distance(strack_pool, detections, dist_size, dist_size_size);

  std::vector<std::vector<int>> matches;
  std::vector<int> u_track, u_detection;
  linear_assignment(dists, dist_size, dist_size_size, match_thresh_, matches, u_track, u_detection);

  for (int i = 0; i < matches.size(); i++)
  {
    STrack *track = strack_pool[matches[i][0]];
    STrack *det = &detections[matches[i][1]];
    if (track->state == TrackState::Tracked)
    {
      track->update(*det, this->frame_id_);
      activated_stracks.push_back(*track);
    }
    else
    {
      track->re_activate(*det, this->frame_id_, false);
      refind_stracks.push_back(*track);
    }
  }

  ////////////////// Step 3: Second association, using low score dets //////////////////
  for (int i = 0; i < u_detection.size(); i++)
  {
    detections_cp.push_back(detections[u_detection[i]]);
  }
  detections.clear();
  detections.assign(detections_low.begin(), detections_low.end());

  for (int i = 0; i < u_track.size(); i++)
  {
    if (strack_pool[u_track[i]]->state == TrackState::Tracked)
    {
      r_tracked_stracks.push_back(strack_pool[u_track[i]]);
    }
  }

  dists.clear();
  dists = iou_distance(r_tracked_stracks, detections, dist_size, dist_size_size);

  matches.clear();
  u_track.clear();
  u_detection.clear();
  linear_assignment(dists, dist_size, dist_size_size, 0.5, matches, u_track, u_detection);

  for (int i = 0; i < matches.size(); i++)
  {
    STrack *track = r_tracked_stracks[matches[i][0]];
    STrack *det = &detections[matches[i][1]];
    if (track->state == TrackState::Tracked)
    {
      track->update(*det, this->frame_id_);
      activated_stracks.push_back(*track);
    }
    else
    {
      track->re_activate(*det, this->frame_id_, false);
      refind_stracks.push_back(*track);
    }
  }

  for (int i = 0; i < u_track.size(); i++)
  {
    STrack *track = r_tracked_stracks[u_track[i]];
    if (track->state != TrackState::Lost)
    {
      track->mark_lost();
      lost_stracks.push_back(*track);
    }
  }

  // Deal with unconfirmed tracks, usually tracks with only one beginning frame
  detections.clear();
  detections.assign(detections_cp.begin(), detections_cp.end());

  dists.clear();
  dists = iou_distance(unconfirmed, detections, dist_size, dist_size_size);

  matches.clear();
  std::vector<int> u_unconfirmed;
  u_detection.clear();
  linear_assignment(dists, dist_size, dist_size_size, 0.7, matches, u_unconfirmed, u_detection);

  for (int i = 0; i < matches.size(); i++)
  {
    unconfirmed[matches[i][0]]->update(detections[matches[i][1]], this->frame_id_);
    activated_stracks.push_back(*unconfirmed[matches[i][0]]);
  }

  for (int i = 0; i < u_unconfirmed.size(); i++)
  {
    STrack *track = unconfirmed[u_unconfirmed[i]];
    track->mark_removed();
    removed_stracks.push_back(*track);
  }

  ////////////////// Step 4: Init new stracks //////////////////
  for (int i = 0; i < u_detection.size(); i++)
  {
    STrack *track = &detections[u_detection[i]];
    if (track->score < this->det_thresh_)
      continue;
    track->activate(this->kalman_filter_, this->frame_id_);
    activated_stracks.push_back(*track);
  }

  ////////////////// Step 5: Update state //////////////////
  for (int i = 0; i < this->lost_stracks_.size(); i++)
  {
    if (this->frame_id_ - this->lost_stracks_[i].end_frame() > this->max_time_lost_)
    {
      this->lost_stracks_[i].mark_removed();
      removed_stracks.push_back(this->lost_stracks_[i]);
    }
  }

  for (int i = 0; i < this->tracked_stracks_.size(); i++)
  {
    if (this->tracked_stracks_[i].state == TrackState::Tracked)
    {
      tracked_stracks_swap.push_back(this->tracked_stracks_[i]);
    }
  }
  this->tracked_stracks_.clear();
  this->tracked_stracks_.assign(tracked_stracks_swap.begin(), tracked_stracks_swap.end());

  this->tracked_stracks_ = joint_stracks(this->tracked_stracks_, activated_stracks);
  this->tracked_stracks_ = joint_stracks(this->tracked_stracks_, refind_stracks);

  // std::cout << activated_stracks.size() << std::endl;

  this->lost_stracks_ = sub_stracks(this->lost_stracks_, this->tracked_stracks_);
  for (int i = 0; i < lost_stracks.size(); i++)
  {
    this->lost_stracks_.push_back(lost_stracks[i]);
  }

  this->lost_stracks_ = sub_stracks(this->lost_stracks_, this->removed_stracks_);
  for (int i = 0; i < removed_stracks.size(); i++)
  {
    this->removed_stracks_.push_back(removed_stracks[i]);
  }

  remove_duplicate_stracks(resa, resb, this->tracked_stracks_, this->lost_stracks_);

  this->tracked_stracks_.clear();
  this->tracked_stracks_.assign(resa.begin(), resa.end());
  this->lost_stracks_.clear();
  this->lost_stracks_.assign(resb.begin(), resb.end());

  for (int i = 0; i < this->tracked_stracks_.size(); i++)
  {
    if (this->tracked_stracks_[i].is_activated)
    {
      output_stracks.push_back(this->tracked_stracks_[i]);
    }
  }
  return output_stracks;
}
