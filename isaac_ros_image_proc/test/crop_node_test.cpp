// SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
// Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>

#include <chrono>
#include <thread>

#include "isaac_ros_image_proc/crop_node.hpp"
#include "rclcpp/rclcpp.hpp"

// Objective: to cover code lines where exceptions are thrown
// Approach: send Invalid Arguments for node parameters to trigger the exception

TEST(crop_node_test, test_invalid_output_dimension)
{
  rclcpp::init(0, nullptr);
  rclcpp::NodeOptions options;
  options.append_parameter_override("crop_mode", "CENTER");
  options.append_parameter_override("input_width", 0);
  EXPECT_THROW(
  {
    try {
      nvidia::isaac_ros::image_proc::CropNode crop_node(options);
    } catch (const std::invalid_argument & e) {
      EXPECT_THAT(e.what(), testing::HasSubstr("Invalid output dimension"));
      throw;
    } catch (const rclcpp::exceptions::InvalidParameterValueException & e) {
      EXPECT_THAT(e.what(), testing::HasSubstr("No parameter value set"));
      throw;
    }
  }, std::invalid_argument);
  rclcpp::shutdown();
}

TEST(crop_node_test, test_empty_crop_mode)
{
  rclcpp::init(0, nullptr);
  rclcpp::NodeOptions options;
  options.append_parameter_override("crop_mode", "");
  options.append_parameter_override("input_width", 1);
  options.append_parameter_override("input_height", 1);
  options.append_parameter_override("crop_width", 1);
  options.append_parameter_override("crop_height", 1);
  EXPECT_THROW(
  {
    try {
      nvidia::isaac_ros::image_proc::CropNode crop_node(options);
    } catch (const std::invalid_argument & e) {
      EXPECT_THAT(e.what(), testing::HasSubstr("Crop Mode is not set"));
      throw;
    } catch (const rclcpp::exceptions::InvalidParameterValueException & e) {
      EXPECT_THAT(e.what(), testing::HasSubstr("No parameter value set"));
      throw;
    }
  }, std::invalid_argument);
  rclcpp::shutdown();
}

TEST(crop_node_test, test_unsupported_crop_mode)
{
  rclcpp::init(0, nullptr);
  rclcpp::NodeOptions options;
  options.append_parameter_override("crop_mode", "INVALID");
  options.append_parameter_override("input_width", 1);
  options.append_parameter_override("input_height", 1);
  options.append_parameter_override("crop_width", 1);
  options.append_parameter_override("crop_height", 1);
  EXPECT_THROW(
  {
    try {
      nvidia::isaac_ros::image_proc::CropNode crop_node(options);
    } catch (const std::invalid_argument & e) {
      EXPECT_THAT(e.what(), testing::HasSubstr("Unsupported crop mode."));
      throw;
    } catch (const rclcpp::exceptions::InvalidParameterValueException & e) {
      EXPECT_THAT(e.what(), testing::HasSubstr("No parameter value set"));
      throw;
    }
  }, std::invalid_argument);
  rclcpp::shutdown();
}

// Objective: a crop shifts the principal point without rescaling the calibration.
TEST(crop_node_test, test_crop_camera_info)
{
  rclcpp::init(0, nullptr);
  rclcpp::NodeOptions options;
  options.append_parameter_override("crop_mode", "CENTER");
  options.append_parameter_override("input_width", 64);
  options.append_parameter_override("input_height", 48);
  options.append_parameter_override("crop_width", 32);
  options.append_parameter_override("crop_height", 32);
  auto crop_node = std::make_shared<nvidia::isaac_ros::image_proc::CropNode>(options);
  auto client = std::make_shared<rclcpp::Node>("crop_node_test_client");
  auto image_pub = client->create_publisher<sensor_msgs::msg::Image>("image", 10);
  auto info_pub = client->create_publisher<sensor_msgs::msg::CameraInfo>("camera_info", 10);
  sensor_msgs::msg::CameraInfo::ConstSharedPtr output;
  auto info_sub = client->create_subscription<sensor_msgs::msg::CameraInfo>(
    "crop/camera_info", 10,
    [&output](sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) {output = msg;});
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(crop_node);
  executor.add_node(client);

  sensor_msgs::msg::Image image;
  image.width = 64;
  image.height = 48;
  image.encoding = "rgb8";
  image.step = image.width * 3;
  image.data.resize(image.height * image.step);
  sensor_msgs::msg::CameraInfo info;
  info.width = image.width;
  info.height = image.height;
  info.k = {64.5, 0.0, 33.2, 0.0, 63.75, 24.1, 0.0, 0.0, 1.0};
  info.p = {65.0, 0.0, 32.5, -9.75, 0.0, 65.1, 23.9, 0.3, 0.0, 0.0, 1.0, 0.0};

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!output && std::chrono::steady_clock::now() < deadline) {
    image_pub->publish(image);
    info_pub->publish(info);
    executor.spin_some();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_NE(output, nullptr);
  // CENTER crops from (16, 8).
  auto k = info.k;
  k[2] -= 16;
  k[5] -= 8;
  auto p = info.p;
  p[2] -= 16;
  p[6] -= 8;
  EXPECT_EQ(output->k, k);
  EXPECT_EQ(output->p, p);
  rclcpp::shutdown();
}

int main(int argc, char ** argv)
{
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
