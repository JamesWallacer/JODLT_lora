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
#include <iostream>
#include <string>
#include <thread>
#include <chrono>
#include <atomic>
#include <memory>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <functional>
#include <unordered_map>
#include <fstream>
#include <nlohmann/json.hpp>

#include "framework/streaming_pipeline.h"
#include "framework/data_object.h"
#include "framework/processing_task.h"

#include "common/package.h"
#include "utils/logger.h"

#include "sink/test_consumer/test_consumer.h"
#include "source/pcap_producer/pcap_producer.h"
#include "source/readfile_producer/readfile_producer.h"
#include "source/readvideo_producer/readvideo_producer.h"
#include "tasks/background_extractor/background_extractor.h"
#include "tasks/foreground_extractor/foreground_extractor.h"
#include "tasks/img_compressor/img_compressor.h"
#include "tasks/object_tracker/object_tracker.h"
#include "tasks/xfeat_extractor/xfeat_extractor.h"
#include "tasks/transmit_stream/transmit_stream.h"

#include "utils/cuda_unified_allocator.h"

// 使用nlohmann/json库
using json = nlohmann::json;

// 读取配置文件的函数
json readConfigFile(const std::string &configPath)
{
    LOG.info("读取配置文件: %s", configPath.c_str());
    std::ifstream configFile(configPath);
    if (!configFile.is_open())
    {
        LOG.error("无法打开配置文件: %s", configPath.c_str());
        throw std::runtime_error("无法打开配置文件");
    }

    json config;
    try
    {
        configFile >> config;
    }
    catch (const std::exception &e)
    {
        LOG.error("解析配置文件失败: %s", e.what());
        throw;
    }

    return config;
}

// 计算图构建函数
void buildStreamingComputeGraph(std::shared_ptr<GryFlux::PipelineBuilder> builder,
                                std::shared_ptr<GryFlux::DataObject> input,
                                const std::string &outputId,
                                GryFlux::TaskRegistry *taskRegistry)
{
    // 输入节点
    auto inputNode = builder->addInput("input", input);

    // 使用注册表中的任务构建计算图
    auto object_detectNode = builder->addTask("objectTracker",
                                              taskRegistry->getProcessFunction("objectTracker"),
                                              {inputNode});

    auto xfeatNode = builder->addTask("xfeatExtractor",
                                      taskRegistry->getProcessFunction("xfeatExtractor"),
                                      {inputNode});

    auto compress_imgNode = builder->addTask("compressImage",
                                             taskRegistry->getProcessFunction("compressImage"),
                                             {inputNode});

    auto compress_foreNode = builder->addTask("extractForeground",
                                              taskRegistry->getProcessFunction("extractForeground"),
                                              {object_detectNode, xfeatNode, compress_imgNode});

    auto compress_backNode = builder->addTask("extractBackground",
                                              taskRegistry->getProcessFunction("extractBackground"),
                                              {xfeatNode, compress_imgNode});

    // 输出节点，使用指定的outputId
    builder->addTask("transmitStream",
                     taskRegistry->getProcessFunction("transmitStream"),
                     {compress_foreNode, compress_backNode});
}

void initLogger()
{
    LOG.setLevel(GryFlux::LogLevel::DEBUG);
    LOG.setOutputType(GryFlux::LogOutputType::BOTH);
    LOG.setAppName("JODLT");
    //  如果logs目录不存在，创建logs目录
    std::filesystem::path dirPath("./logs");
    if (!std::filesystem::exists(dirPath))
    {
        try
        {
            std::filesystem::create_directories(dirPath);
        }
        catch (const std::exception &e)
        {
            LOG.error("无法创建日志目录: %s", e.what());
        }
    }
    LOG.setLogFileRoot("./logs");
}

int main(int argc, char **argv)
{
    initLogger();

    // 检查命令行参数
    if (argc < 2)
    {
        LOG.error("用法: %s <配置文件路径>", argv[0]);
        return 1;
    }

    // 读取配置文件
    std::string configPath = argv[1];
    json config;
    try
    {
        config = readConfigFile(configPath);
    }
    catch (const std::exception &e)
    {
        LOG.error("配置文件读取失败: %s", e.what());
        return 1;
    }

    CUDAUnifiedAllocator *gAllocator = new CUDAUnifiedAllocator();
    // 创建全局任务注册表
    GryFlux::TaskRegistry *taskRegistry = new GryFlux::TaskRegistry();

    // 从配置文件中读取模型路径
    std::string dla_model_path = config["models"]["dla_model_path"];
    std::string trt_model_path = config["models"]["trt_model_path"];
    std::string xfeat_model_path = config["models"]["xfeat_model_path"];
    std::string match_model_path = config["models"]["match_model_path"];
    std::string plugin_lib_path = config["models"]["plugin_lib_path"];
    std::string vqvae_model_path = config["models"]["vqvae_model_path"];

    // 从配置文件中读取敌我识别参数
    float brightness_threshold = config["identification"]["brightness_threshold"];

    // 读取变换矩阵
    cv::Mat transform_matrix = cv::Mat::eye(3, 3, CV_64F);
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            transform_matrix.at<double>(i, j) = config["identification"]["transform_matrix"][i * 3 + j];
        }
    }

    // 从配置文件中读取跟踪器参数
    float det_thresh = config["tracker"]["det_thresh"];
    float track_thresh = config["tracker"]["track_thresh"];
    float match_thresh = config["tracker"]["match_thresh"];
    int max_time_lost = config["tracker"]["max_time_lost"];

    // 从配置文件中读取是否使用关键帧模式
    bool is_key_frame_mode = config["FG/BG-separation"]["is_key_frame_mode"];
    int image_width = config["FG/BG-separation"]["width"];
    int image_height = config["FG/BG-separation"]["height"];
    int block_size = config["FG/BG-separation"]["downsample_ratio"];

    // 从配置文件中读取线程数和数据路径
    int thread_count = config["pipeline"]["thread_count"];
    bool enable_profiling = config["pipeline"]["enable_profiling"];

    // 从配置文件中读取数据路径
    std::string data_path = config["input"]["data_path"];

    std::string serial_device = 
        config.contains("transmit_stream") && config["transmit_stream"].contains("serial_device")
            ? static_cast<std::string>(config["transmit_stream"]["serial_device"]) 
            : std::string("/dev/ttyTHS1");
    int serial_baudrate = 
        config.contains("transmit_stream") && config["transmit_stream"].contains("serial_baudrate")
            ? static_cast<int>(config["transmit_stream"]["serial_baudrate"]) 
            : 115200;

    // 注册各种处理任务
    taskRegistry->registerTask<GryFlux::ObjectTracker>("objectTracker",
                                                       std::map<std::string, std::string>{{"dla", dla_model_path},
                                                                                          {"trt", trt_model_path}},
                                                       det_thresh,
                                                       track_thresh,
                                                       match_thresh,
                                                       max_time_lost,
                                                       brightness_threshold,
                                                       transform_matrix);

    taskRegistry->registerTask<GryFlux::XfeatExtractor>("xfeatExtractor",
                                                        gAllocator,
                                                        std::map<std::string, std::string>{{"xfeat", xfeat_model_path},
                                                                                           {"match", match_model_path},
                                                                                           {"plugin_lib", plugin_lib_path}},
                                                        is_key_frame_mode);

    taskRegistry->registerTask<GryFlux::ImageCompressor>("compressImage",
                                                         gAllocator,
                                                         vqvae_model_path);
    taskRegistry->registerTask<GryFlux::ForegroundExtractor>("extractForeground", image_width, image_height, block_size, is_key_frame_mode);
    taskRegistry->registerTask<GryFlux::BackgroundExtractor>("extractBackground", image_width, image_height, block_size, is_key_frame_mode);
    taskRegistry->registerTask<GryFlux::TransmitStream>("transmitStream", serial_device, serial_baudrate);

    // 创建流式处理管道
    GryFlux::StreamingPipeline pipeline(thread_count);

    // 启用性能分析
    pipeline.enableProfiling(enable_profiling);

    // 设置输出节点ID
    pipeline.setOutputNodeId("transmitStream");

    // 设置处理函数
    pipeline.setProcessor([&taskRegistry](std::shared_ptr<GryFlux::PipelineBuilder> builder,
                                          std::shared_ptr<GryFlux::DataObject> input,
                                          const std::string &outputId)
                          {
        // 调用命名函数
        buildStreamingComputeGraph(builder, input, outputId, taskRegistry); });

    // 启动管道
    pipeline.start();

    // 创建控制标志，表示是否仍在运行
    std::atomic<bool> running(true);

    // 创建输入生产者和消费者
    GryFlux::ReadVideoProducer producer(pipeline, running, gAllocator, data_path);
    GryFlux::TestConsumer consumer(pipeline, running, gAllocator);

    // 启动生产者和消费者
    producer.start();
    consumer.start();

    // 等待生产者和消费者线程结束
    producer.join();
    LOG.info("[main] Producer finished");

    consumer.join();
    LOG.info("[main] Consumer finished, processed %d frames", consumer.getProcessedFrames());

    pipeline.stop();
    LOG.info("[main] Pipeline stopped");

    delete taskRegistry;
    delete gAllocator;
    return 0;
}
