#include <zmq.hpp>
#include <string>
#include <iostream>
#include <thread>
#include <vector>
#include <random>
#include <chrono>
#include "utils/zero_mq_client.h"
#include "utils/threadsafe_queue.h"
#include "utils/logger.h"
#include "common/package_land_station.h"

int main(int argc, char *argv[])

{
    std::string ipc_path = "/tmp/zmq-test" + std::to_string(std::atoi(argv[1]));
    std::cout << ipc_path << std::endl;
    std::string topic = "test";
    int jpeg_quality = 50;
    std::string endpoint = "ipc://" + ipc_path;
    ZeroMqPublisher *zero_mq_send = new ZeroMqPublisher(endpoint, topic);

    auto inputdata = std::make_shared<DataPackageLandStation>();
    inputdata->set_timestamp(1234567890);

    int uav_id = 1;
    int camera_type = 1;
    double cm[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    inputdata->set_camera_info(uav_id, camera_type, cm);
    inputdata->set_laser_distance(10.0);
    inputdata->set_obj_num(2);
    ObjectInfo obj1;
    obj1.uid = 1;
    obj1.tracker_id = 17;
    obj1.rect = {56, 87, 34, 67};
    obj1.prob = 0.9;
    obj1.label = 1;
    obj1.wgs84[0] = 1.0;
    obj1.wgs84[1] = 2.0;
    obj1.wgs84[2] = 3.0;
    ObjectInfo obj2;
    obj2.uid = 2;
    obj2.tracker_id = 1025;
    obj2.rect = {200, 187, 134, 167};
    obj2.prob = 0.8;
    obj2.label = 2;
    obj2.wgs84[0] = 4.0;
    obj2.wgs84[1] = 5.0;
    obj2.wgs84[2] = 6.0;

    inputdata->push_object_info(obj1);
    inputdata->push_object_info(obj2);

    float h[9] = {1.0, 0.0, 0.0,
                  0.0, 1.0, 0.0,
                  0.0, 0.0, 1.0};
    inputdata->set_homography(h);

    cv::Mat rgb = cv::Mat::zeros(1080, 1280, CV_8UC3);
    // 添加文字到图像上
    std::string text = "Hello, OpenCV!";

    // 设置文字参数
    int fontFace = cv::FONT_HERSHEY_SIMPLEX; // 字体
    double fontScale = 2.0;                  // 字体大小
    int thickness = 3;                       // 线条粗细
    cv::Scalar textColor(0, 255, 255);       // 黄色文字 (BGR格式)

    // 获取文字的大小，用于居中放置
    int baseline = 0;
    cv::Size textSize = cv::getTextSize(text, fontFace, fontScale, thickness, &baseline);

    // 计算文字放置的位置（图像中心）
    cv::Point textOrg((rgb.cols - textSize.width) / 2,
                      (rgb.rows + textSize.height) / 2);

    // 将文字添加到图像上
    cv::putText(rgb, text, textOrg, fontFace, fontScale, textColor, thickness);

    // 添加额外的文字行
    std::string text2 = "OpenCV Image Processing";
    cv::Point textOrg2((rgb.cols - textSize.width) / 2,
                       (rgb.rows + textSize.height) / 2 + 60);
    cv::putText(rgb, text2, textOrg2, fontFace, fontScale, cv::Scalar(0, 255, 0), thickness);

    inputdata->set_rgb(rgb);

    inputdata->set_jpeg_quality(jpeg_quality);
    inputdata->encoder_stream();
    inputdata->encoder_stream_to_location();
    const uint8_t *stream = inputdata->get_location_stream();
    const size_t stream_length = inputdata->get_location_stream_length();

    std::cout << "发送数据大小: " << stream_length << std::endl;
    // 发送数据
    zero_mq_send->publish((uint8_t *)stream, stream_length);

    {
        // 解析数据
        uint64_t timestamp = inputdata->get_timestamp();
        std::cout << "时间戳: " << timestamp << std::endl;
        uint8_t uav_id = inputdata->get_uav_id();
        uint8_t camera_type = inputdata->get_camera_type();
        std::cout << "无人机ID: " << (int)uav_id << std::endl;
        std::cout << "相机类型: " << (int)camera_type << std::endl;
        float laser_distance = inputdata->get_laser_distance();
        std::cout << "激光距离: " << laser_distance << std::endl;
        uint8_t obj_num = inputdata->get_obj_num();
        std::cout << "目标数量: " << (int)obj_num << std::endl;
        std::vector<ObjectInfo> object_info = inputdata->get_object_info();
        for (const auto &obj : object_info)
        {
            std::cout << "跟踪器ID: " << (int)obj.tracker_id << std::endl;
            std::cout << "矩形框: (" << obj.rect.x << ", " << obj.rect.y << ", " << obj.rect.w << ", " << obj.rect.h << ")" << std::endl;
            std::cout << "标签: " << (int)obj.label << std::endl;
        }
        // 获取单应矩阵
        Homography homography = inputdata->get_homography();
        std::cout << "单应矩阵: ";
        for (int i = 0; i < 9; i++)
        {
            std::cout << homography.h[i] << " ";
        }
        std::cout << std::endl;
        // 获取相机矩阵
        CameraMatrix camera_matrix = inputdata->get_camera_matrix();
        std::cout << "相机矩阵: ";
        std::cout << camera_matrix.member.x << " "
                  << camera_matrix.member.y << " "
                  << camera_matrix.member.z << " "
                  << camera_matrix.member.yaw << " "
                  << camera_matrix.member.pitch << " "
                  << camera_matrix.member.roll;
        std::cout << std::endl;
    }

    std::cout << "数据发送完成" << std::endl;
}
