/*************************************************************************************************************************
 * Copyright 2025 WS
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
#include <nlohmann/json.hpp>
#include "utils/time_prior.h"

#include "framework/streaming_pipeline.h"
#include "framework/data_object.h"
#include "framework/processing_task.h"

#include "common/package.h"
#include "utils/logger.h"

#include "sink/land_station_consumer/land_station_consumer.h"
#include "source/land_stream_center/land_stream_center.h"
#include "tasks/img_reconstruct/img_reconstruct.h"
#include "tasks/to_visualization/to_visualization.h"
#include "tasks/transmit_to_location/transmit_to_location.h"
#include "tasks/save_stream/save_stream.h"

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

std::shared_ptr<TimePriorQueue> g_package_queue = std::make_shared<TimePriorQueue>();

// 计算图构建函数
void buildStreamingComputeGraph(std::shared_ptr<GryFlux::PipelineBuilder> builder,
                                std::shared_ptr<GryFlux::DataObject> input,
                                const std::string &outputId,
                                GryFlux::TaskRegistry &taskRegistry)
{
    // 输入节点
    auto inputNode = builder->addInput("input", input);

    // 使用注册表中的任务构建计算图
    auto saveStreamNode = builder->addTask("saveStream",
                                          taskRegistry.getProcessFunction("saveStream"),
                                          {inputNode});

    auto rebuild_img_Node = builder->addTask("imgReconstruct",
                                             taskRegistry.getProcessFunction("imgReconstruct"),
                                             {saveStreamNode});
    auto transmitToLocationNode = builder->addTask("transmitToLocation",
                                                   taskRegistry.getProcessFunction("transmitToLocation"),
                                                   {rebuild_img_Node});
    auto toVisualizationNode = builder->addTask("toVisualization",
                                                taskRegistry.getProcessFunction("toVisualization"),
                                                {transmitToLocationNode});
}

void initLogger()
{
    LOG.setLevel(GryFlux::LogLevel::DEBUG);
    LOG.setOutputType(GryFlux::LogOutputType::BOTH);
    LOG.setAppName("StreamingExample");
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
    GryFlux::TaskRegistry taskRegistry;

    std::string vqvae_model_path = config["models"]["vqvae_model_path"];
    std::string eth_name = config["land_stream_center"]["eth"];
    std::string ip = config["land_stream_center"]["host"];
    int port = config["land_stream_center"]["port"];

    std::string ip_to_vis = config["to_visualization"]["host"];
    int port_to_vis = config["to_visualization"]["port"];

    std::string ipc_path = config["transmit_to_location"]["ipc_path"];
    std::string topic = config["transmit_to_location"]["topic"];
    int jpeg_quality = config["transmit_to_location"]["jpeg_quality"];

    std::string filename = config["save_stream"]["filename"];
    bool enable_saver = config["save_stream"]["enable_saver"];

    // 注册各种处理任务
    taskRegistry.registerTask<GryFlux::SaveStream>("saveStream", filename, enable_saver);
    taskRegistry.registerTask<GryFlux::ImgReconstruct>("imgReconstruct", gAllocator, 1280, 1080, 8, true, false, vqvae_model_path);
    taskRegistry.registerTask<GryFlux::ToVisualization>("toVisualization", ip_to_vis, port_to_vis);

    taskRegistry.registerTask<GryFlux::TransmitToLocation>("transmitToLocation", ipc_path, topic, jpeg_quality);

    // 创建流式处理管道
    GryFlux::StreamingPipeline pipeline(10); // 使用10个线程

    // 启用性能分析
    pipeline.enableProfiling(true);

    // 设置输出节点ID
    pipeline.setOutputNodeId("toVisualization");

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
    GryFlux::LandStreamCenter producer(pipeline, running, gAllocator, eth_name, ip, port);
    GryFlux::LandStationConsumer consumer(pipeline, running, gAllocator);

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
    delete gAllocator;
    return 0;
}
