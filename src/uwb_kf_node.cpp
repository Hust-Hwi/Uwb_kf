#include <iostream>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <cstring>
#include <cmath>
#include <thread>
#include <cstdlib>
#include <string>
#include <regex>
#include <cstdio>
#include <mutex>              
#include <condition_variable> 
#include <Eigen/Dense>

// ROS 2 相关头文件
#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"

using namespace Eigen;

void normalize_angle(double& angle) {
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
}

class KalmanFilter2D {
public:
    double dt;
    Vector4d X;
    Matrix4d P, A, Q;
    Matrix<double, 2, 4> H;
    Matrix2d R;
    bool is_initialized;

    KalmanFilter2D(double dt = 0.1) : dt(dt), is_initialized(false) {
        X = Vector4d::Zero();
        P = Matrix4d::Identity();
        A = Matrix4d::Identity();
        A(0, 2) = dt;
        A(1, 3) = dt;
        H << 1, 0, 0, 0,
             0, 1, 0, 0; 
        R = Matrix2d::Identity() * 500.0; 
        
        double q_pos = 0.1;    
        double q_vel = 1.0;   
        Q = Matrix4d::Zero();
        Q(0, 0) = q_pos * dt;
        Q(1, 1) = q_pos * dt;
        Q(2, 2) = q_vel * dt;
        Q(3, 3) = q_vel * dt;
    }

    void update_dt(double new_dt) {
        if (new_dt > 0) {
            dt = new_dt;
            A(0, 2) = dt;
            A(1, 3) = dt;
            double q_pos = 0.1;    
            double q_vel = 1.0; 
            Q(0, 0) = q_pos * dt;
            Q(1, 1) = q_pos * dt;
            Q(2, 2) = q_vel * dt;
            Q(3, 3) = q_vel * dt;
        }
    }

    void update_R_matrix(double x, double y, double sigma_r = 5.0, double sigma_theta_deg = 3.0, double scale_factor = 1000.0) {
        double r = std::hypot(x, y);
        double theta = std::atan2(y, x);
        double sigma_theta = sigma_theta_deg * M_PI / 180.0;
        double r_var = sigma_r * sigma_r;
        double theta_var_proj = std::pow(r * sigma_theta, 2);
        double cos_th = std::cos(theta);
        double sin_th = std::sin(theta);
        
        R(0, 0) = r_var * std::pow(cos_th, 2) + theta_var_proj * std::pow(sin_th, 2);
        R(1, 1) = r_var * std::pow(sin_th, 2) + theta_var_proj * std::pow(cos_th, 2);
        R(0, 1) = (r_var - theta_var_proj) * sin_th * cos_th;
        R(1, 0) = R(0, 1);
        R *= scale_factor;
    }

    void predict() {
        X = A * X;
        P = A * P * A.transpose() + Q;
    }

    Vector4d update(const Vector2d& z) {
        if (!is_initialized) {
            X(0) = z(0);
            X(1) = z(1);
            X(2) = 0.0; 
            X(3) = 0.0;
            is_initialized = true;
            return X;
        }
        Matrix2d S = H * P * H.transpose() + R;
        Matrix<double, 4, 2> K = P * H.transpose() * S.inverse();
        Vector2d y = z - H * X;
        X = X + K * y;
        P = P - K * H * P;
        return X;
    }
};

class UwbApiClient {
public:
    UwbApiClient(const std::string& base_url, rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr nav_pub, rclcpp::Node* node) 
        : base_url_(base_url), nav_pub_(nav_pub), node_(node), is_running_(true), has_new_goal_(false) {
        worker_thread_ = std::thread(&UwbApiClient::networkWorkerLoop, this);
    }

    ~UwbApiClient() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            is_running_ = false;
        }
        cv_.notify_one();
        if (worker_thread_.joinable()) {
            worker_thread_.join();
        }
    }

    void updateLatestGoal(double body_x, double body_y, double body_yaw) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            latest_goal_body_x_ = body_x;
            latest_goal_body_y_ = body_y;
            latest_goal_body_yaw_ = body_yaw;
            has_new_goal_ = true; 
        }
        cv_.notify_one(); 
    }

private:
    void networkWorkerLoop() {
        std::string get_url = base_url_ + "/getLocalization";
        std::string post_url = base_url_ + "/setGoals";
        std::string goto_url = base_url_ + "/goto";

        while (true) {
            double b_x, b_y, b_yaw;

            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return has_new_goal_ || !is_running_; });
                
                if (!is_running_) break;

                b_x = latest_goal_body_x_;
                b_y = latest_goal_body_y_;
                b_yaw = latest_goal_body_yaw_;
                has_new_goal_ = false; // 重置标记
            }

            std::string response = "";
            char buffer[128];
            std::string get_cmd = "curl --connect-timeout 1 --max-time 1.5 -s -X GET " + get_url;
            FILE* pipe = popen(get_cmd.c_str(), "r");
            if (pipe) {
                while (fgets(buffer, sizeof(buffer), pipe) != NULL) {
                    response += buffer;
                }
                pclose(pipe);
            }

            if (response.empty()) {
                RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 2000, "获取机器人位姿超时(网络不通或延迟过高)，跳过此点");
                continue;
            }

            std::regex code_re("\"code\"\\s*:\\s*(\\d+)");
            std::regex pos_re("\"position\"\\s*:\\s*\\[\\s*([\\-\\d\\.]+)\\s*,\\s*([\\-\\d\\.]+)");
            std::regex ori_re("\"orientation\"\\s*:\\s*([\\-\\d\\.]+)");

            std::smatch match;
            int code = -1;
            if (std::regex_search(response, match, code_re)) {
                code = std::stoi(match[1].str());
            } else {
                RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 2000, "JSON中找不到 code. 原始返回: %s", response.c_str());
                continue;
            }

            if (code != 0) {
                RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 2000, "获取位姿失败, code=%d. 原始返回: %s", code, response.c_str());
                continue;
            }

            double robot_x = 0.0, robot_y = 0.0, robot_yaw = 0.0;
            if (std::regex_search(response, match, pos_re)) {
                robot_x = std::stod(match[1].str());
                robot_y = std::stod(match[2].str());
            } else {
                RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 2000, "JSON中找不到 position. 原始返回: %s", response.c_str());
                continue;
            }

            if (std::regex_search(response, match, ori_re)) {
                robot_yaw = std::stod(match[1].str());
            } else {
                RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 2000, "JSON中找不到 orientation. 原始返回: %s", response.c_str());
                continue;
            }

           
            double world_x = robot_x + b_x * std::cos(robot_yaw) - b_y * std::sin(robot_yaw);
            double world_y = robot_y + b_x * std::sin(robot_yaw) + b_y * std::cos(robot_yaw);
            
 
            double final_yaw = robot_yaw + b_yaw; 
            
 
            while (final_yaw > M_PI) final_yaw -= 2.0 * M_PI;
            while (final_yaw < -M_PI) final_yaw += 2.0 * M_PI;

            geometry_msgs::msg::PoseStamped nav_msg;
            nav_msg.header.stamp = node_->now();
            nav_msg.header.frame_id = "map"; 
            nav_msg.pose.position.x = world_x;
            nav_msg.pose.position.y = world_y;
            nav_msg.pose.orientation.z = std::sin(final_yaw / 2.0);
            nav_msg.pose.orientation.w = std::cos(final_yaw / 2.0);
            nav_pub_->publish(nav_msg);

            char cmd[512];
            snprintf(cmd, sizeof(cmd),
                     "curl -s -X POST %s -H \"Content-Type: application/json\" "
                     "-d '{\"goal_list\": [{\"x\": %f, \"y\": %f, \"theta\": %f}]}' > /dev/null",
                     post_url.c_str(), world_x, world_y, final_yaw);
            
            if (std::system(cmd) == 0) {
                char goto_cmd[256];
                snprintf(goto_cmd, sizeof(goto_cmd),
                         "curl -s -X POST %s -H \"Content-Type: application/json\" "
                         "-d '{\"goal_id\": 0}' > /dev/null",
                         goto_url.c_str());
                int ret = std::system(goto_cmd);
                if (ret != 0) {
                    RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 2000, "执行 goto 失败！返回值: %d", ret);
                }
                
                RCLCPP_INFO_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000, "成功同步最新追踪点至全局世界地图: X=%.2f, Y=%.2f, YAW=%.2f", world_x, world_y, final_yaw);
            } else {
                RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 2000, "执行 setGoals 失败！");
            }
        }
    }

    std::string base_url_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr nav_pub_;
    rclcpp::Node* node_;

    // 并发控制成员变量
    std::thread worker_thread_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool is_running_;
    bool has_new_goal_;

    // 内存中的最新目标单元素缓冲区
    double latest_goal_body_x_;
    double latest_goal_body_y_;
    double latest_goal_body_yaw_;
};

class UwbTrackNode : public rclcpp::Node {
public:
    UwbTrackNode() : Node("uwb_track_node") {
        raw_pub_ = this->create_publisher<geometry_msgs::msg::PointStamped>("uwb/raw_pose", 10);
        gated_pub_ = this->create_publisher<geometry_msgs::msg::PointStamped>("uwb/gated_pose", 10);
        filtered_pub_ = this->create_publisher<geometry_msgs::msg::PointStamped>("uwb/filtered_pose", 10);
        aggregated_pub_ = this->create_publisher<geometry_msgs::msg::PointStamped>("uwb/aggregated_pose", 10);
        nav_goal_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("uwb/nav_goal", 10);
        raw_dist_angle_pub_ = this->create_publisher<geometry_msgs::msg::PointStamped>("uwb/raw_dist_angle", 10);

        api_client_ = std::make_shared<UwbApiClient>("http://192.168.121.1:10000", nav_goal_pub_, this);
        
        serial_fd_ = init_serial("/dev/uwb");
        if (serial_fd_ < 0) {
            RCLCPP_ERROR(this->get_logger(), "无法打开串口 /dev/uwb");
            throw std::runtime_error("Serial port error");
        }

        RCLCPP_INFO(this->get_logger(), "UWB Track 节点已成功启动运行(新版极坐标系粗滤波)。");
        serial_thread_ = std::thread(&UwbTrackNode::serial_read_loop, this);
    }

    ~UwbTrackNode() {
        if (serial_fd_ >= 0) close(serial_fd_);
        if (serial_thread_.joinable()) serial_thread_.join();
    }

private:
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr raw_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr gated_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr filtered_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr aggregated_pub_; 
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr nav_goal_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr raw_dist_angle_pub_;
    
    int serial_fd_;
    std::thread serial_thread_;
    std::shared_ptr<UwbApiClient> api_client_;
    
    // 追踪目标位置的状态变量
    double last_goal_body_x_ = 0.0;
    double last_goal_body_y_ = 0.0;
    bool goal_initialized_ = false;
    const double FOLLOW_DISTANCE = 2;          // 减去的跟随距离
    const double GOAL_DISTANCE_THRESHOLD = 0.7; // 距离上一次发布的坐标超过此阈值时更新
    const double ABSOLUTE_TRACKING_DISTANCE = 2; // 目标绝对距离大于此阈值时触发追踪

    int init_serial(const char* portname) {
        int fd = open(portname, O_RDWR | O_NOCTTY | O_SYNC);
        if (fd < 0) return -1;
        struct termios tty;
        if (tcgetattr(fd, &tty) != 0) return -1;
        cfsetospeed(&tty, B115200); cfsetispeed(&tty, B115200);
        tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8;
        tty.c_iflag &= ~IGNBRK; tty.c_lflag = 0; tty.c_oflag = 0;
        tty.c_cc[VMIN] = 1; tty.c_cc[VTIME] = 1;
        tty.c_iflag &= ~(IXON | IXOFF | IXANY);
        tty.c_cflag |= (CLOCAL | CREAD);
        tty.c_cflag &= ~(PARENB | PARODD);
        tty.c_cflag &= ~CSTOPB; tty.c_cflag &= ~CRTSCTS;
        if (tcsetattr(fd, TCSANOW, &tty) != 0) return -1;
        return fd;
    }

    void serial_read_loop() {
        KalmanFilter2D kf(0.1);
        

        double last_valid_r = 0.0, last_valid_theta = 0.0;
        double last_valid_x = 0.0, last_valid_y = 0.0; // 新增：有效点XY坐标
        auto last_valid_time = this->now();
        int consecutive_rejects = 0;
        const int MAX_REJECT_COUNT = 40;


        const double MAX_SPEED_R_M_S = 3.0;            // 径向距离最大跳变速度: 8 m/s
        const double MAX_SPEED_THETA_RAD_S = 1;      // 角度最大变换速度
        const double MAX_SPEED_XY_M_S = 3.0;           // 新增：二维平面最大跳变速度: 8 m/s
        const double MIN_RADIUS_FOR_ANGLE_CHECK = 1.0; // 小于 1.0m 时豁免角度跳变检查
        

        double last_raw_r = 0.0, last_raw_theta = 0.0;
        double last_raw_x = 0.0, last_raw_y = 0.0;     // 新增：原始点XY坐标
        auto last_raw_time = this->now();
        int stable_count = 0;                    
        const int REQUIRED_STABLE_FRAMES = 3;    

        rclcpp::Time last_reject_time(0, 0, this->get_clock()->get_clock_type());
        const double NAV_BLOCK_DURATION = 0.0000001;  //拒绝后导航静默期，单位秒，极短时间内连续拒绝会触发静默，防止导航点频繁跳变

        auto last_time = this->now();
        uint8_t buf[256];
        int buf_len = 0;

        double sum_weighted_x = 0.0; double sum_weighted_y = 0.0; double sum_weights = 0.0;
        int agg_count = 0;
        auto agg_window_start = this->now();
        
        const double AGG_WINDOW_SEC = 1.0; 
        const double EXP_WEIGHT_FACTOR = 3.0; 

        while (rclcpp::ok()) {
            uint8_t temp_buf[64];
            int n = read(serial_fd_, temp_buf, sizeof(temp_buf));
            if (n > 0) {
                memcpy(buf + buf_len, temp_buf, n);
                buf_len += n;
                int header_idx = -1;
                for (int i = 0; i <= buf_len - 4; ++i) {
                    if (buf[i]==0xFF && buf[i+1]==0xFF && buf[i+2]==0xFF && buf[i+3]==0xFF) {
                        header_idx = i; break;
                    }
                }
                if (header_idx != -1) {
                    if (header_idx > 0) {
                        memmove(buf, buf + header_idx, buf_len - header_idx);
                        buf_len -= header_idx;
                    }
                    if (buf_len >= 6) {
                        uint16_t packet_length = (buf[4] << 8) | buf[5];
                        if (buf_len >= packet_length) {
                            uint16_t command = (buf[8] << 8) | buf[9];
                            if (command == 0x2001) {
                                uint32_t distance = (buf[20] << 24) | (buf[21] << 16) | (buf[22] << 8) | buf[23];
                                int16_t azimuth = (buf[24] << 8) | buf[25];
                                auto current_time = this->now();
                                

                                geometry_msgs::msg::PointStamped msg_raw_da;
                                msg_raw_da.header.stamp = current_time;
                                msg_raw_da.header.frame_id = "uwb_base_link";
                                msg_raw_da.point.x = distance; 
                                msg_raw_da.point.y = azimuth;  
                                raw_dist_angle_pub_->publish(msg_raw_da);


                                double raw_r = distance / 100.0; // cm 转 m
                                double raw_theta = azimuth * M_PI / 180.0;
                                normalize_angle(raw_theta);


                                double raw_x = raw_r * std::cos(raw_theta);
                                double raw_y = raw_r * std::sin(raw_theta);
                                
                                geometry_msgs::msg::PointStamped msg_raw;
                                msg_raw.header.stamp = current_time;
                                msg_raw.header.frame_id = "uwb_base_link";
                                msg_raw.point.x = raw_x; 
                                msg_raw.point.y = raw_y;
                                raw_pub_->publish(msg_raw);

                                double dt = (current_time - last_time).seconds();
                                last_time = current_time;
                                kf.update_dt(dt); 
                                kf.predict(); 

                                double raw_dt = (current_time - last_raw_time).seconds();


                                if (raw_dt > 0 && raw_dt < 1.0) { 
                                    double raw_speed_r = std::abs(raw_r - last_raw_r) / raw_dt;
                                    
                                    double delta_theta = raw_theta - last_raw_theta;
                                    normalize_angle(delta_theta);
                                    double raw_speed_theta = std::abs(delta_theta) / raw_dt;

                                    // 新增：计算二维平面速度
                                    double raw_speed_xy = std::hypot(raw_x - last_raw_x, raw_y - last_raw_y) / raw_dt;
                                    
                                    bool r_ok = (raw_speed_r <= MAX_SPEED_R_M_S);
                                    bool theta_ok = true;

                                    if (raw_r > MIN_RADIUS_FOR_ANGLE_CHECK) {
                                        theta_ok = (raw_speed_theta <= MAX_SPEED_THETA_RAD_S);
                                    }

                                    // 新增：二维平面速度检验
                                    bool xy_ok = (raw_speed_xy <= MAX_SPEED_XY_M_S);
                                    
                                    if (r_ok && theta_ok && xy_ok) { // 加上 xy_ok 条件
                                        stable_count++; 
                                    } else {
                                        stable_count = 0; 
                                    }
                                } else {
                                    stable_count++; 
                                }
                                
                                last_raw_r = raw_r;
                                last_raw_theta = raw_theta;
                                last_raw_x = raw_x; // 新增
                                last_raw_y = raw_y; // 新增
                                last_raw_time = current_time;

                                bool is_locally_smooth = (stable_count >= REQUIRED_STABLE_FRAMES);
                                bool is_valid = false;
                                

                                if (kf.is_initialized) {
                                    if (is_locally_smooth) {
                                        double dt_valid = (current_time - last_valid_time).seconds();
                                        if (dt_valid > 0) {
                                            double valid_speed_r = std::abs(raw_r - last_valid_r) / dt_valid;
                                            
                                            double dist_theta = raw_theta - last_valid_theta;
                                            normalize_angle(dist_theta);
                                            double valid_speed_theta = std::abs(dist_theta) / dt_valid;

                                            double valid_speed_xy = std::hypot(raw_x - last_valid_x, raw_y - last_valid_y) / dt_valid;
                
                                            bool r_valid = (valid_speed_r <= MAX_SPEED_R_M_S);
                                            bool theta_valid = (raw_r <= MIN_RADIUS_FOR_ANGLE_CHECK) || (valid_speed_theta <= MAX_SPEED_THETA_RAD_S);
                                            
                                            bool xy_valid = (valid_speed_xy <= MAX_SPEED_XY_M_S);

                                            if (r_valid && theta_valid && xy_valid) { // 加上 xy_valid 条件
                                                is_valid = true;
                                            }
                                        }
                                    }
                                } else {
                                    if (is_locally_smooth) {
                                        is_valid = true;
                                    }
                                }

                                if (!is_valid) {
                                    if (kf.is_initialized) {
                                        consecutive_rejects++;
                                        last_reject_time = current_time; 
                                        
                                        if (consecutive_rejects >= MAX_REJECT_COUNT) {
                                            kf.is_initialized = false;
                                            consecutive_rejects = 0;
                                            stable_count = REQUIRED_STABLE_FRAMES; 
                                            is_valid = true; 
                                        }
                                    }
                                } else {
                                    consecutive_rejects = 0;
                                }


                                if (is_valid) {
                                    last_valid_r = raw_r; 
                                    last_valid_theta = raw_theta;
                                    last_valid_x = raw_x; 
                                    last_valid_y = raw_y; 
                                    last_valid_time = current_time; 
                                    
                                    geometry_msgs::msg::PointStamped msg_gated = msg_raw;
                                    gated_pub_->publish(msg_gated);
                                    

                                    kf.update_R_matrix(raw_x, raw_y, 0.1, 5.0, 20.0);
                                    Vector2d z(raw_x, raw_y); 
                                    Vector4d state = kf.update(z);
                                    

                                    double filtered_x_m = state(0);
                                    double filtered_y_m = state(1);
                                    
                                    geometry_msgs::msg::PointStamped msg_filt;
                                    msg_filt.header.stamp = current_time;
                                    msg_filt.header.frame_id = "uwb_base_link";
                                    msg_filt.point.x = filtered_x_m; 
                                    msg_filt.point.y = filtered_y_m; 
                                    filtered_pub_->publish(msg_filt);


                                    double t_offset = (current_time - agg_window_start).seconds();
                                    double weight = std::exp(EXP_WEIGHT_FACTOR * t_offset);
                                    sum_weighted_x += filtered_x_m * weight;
                                    sum_weighted_y += filtered_y_m * weight;
                                    sum_weights += weight; 
                                    agg_count++;

                                    if (t_offset >= AGG_WINDOW_SEC) {
                                        if (agg_count > 0 && sum_weights > 0.0) {
                                            double final_agg_x = sum_weighted_x / sum_weights;
                                            double final_agg_y = sum_weighted_y / sum_weights;
                                            
                                            geometry_msgs::msg::PointStamped msg_agg;
                                            msg_agg.header.stamp = current_time;
                                            msg_agg.header.frame_id = "uwb_base_link";
                                            msg_agg.point.x = final_agg_x; 
                                            msg_agg.point.y = final_agg_y;
                                            aggregated_pub_->publish(msg_agg);

                                            double d = std::hypot(final_agg_x, final_agg_y);
                                            double target_x = 0.0, target_y = 0.0;

                                            if (d > FOLLOW_DISTANCE) {
                                                double scale = (d - FOLLOW_DISTANCE) / d;
                                                target_x = final_agg_x * scale;
                                                target_y = final_agg_y * scale;
                                            }

                                            bool is_nav_blocked = false;
                                            if (last_reject_time.nanoseconds() != 0) {
                                                is_nav_blocked = (current_time - last_reject_time).seconds() < NAV_BLOCK_DURATION;
                                            }

                                            if (is_nav_blocked) {
                                                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "UWB信号抖动/被遮挡，处于导航静默期，暂停更新目标点。");
                                                goal_initialized_ = false; 
                                            } else {
                                                double dist_to_last_goal = std::hypot(target_x - last_goal_body_x_, target_y - last_goal_body_y_);
                                                
                                                if (!goal_initialized_ || (dist_to_last_goal >= GOAL_DISTANCE_THRESHOLD && d >= ABSOLUTE_TRACKING_DISTANCE)) {
                                                    last_goal_body_x_ = target_x; 
                                                    last_goal_body_y_ = target_y;
                                                    goal_initialized_ = true;

                                                    double body_yaw = std::atan2(final_agg_y, final_agg_x);

                                                    if(api_client_) {
                                                        api_client_->updateLatestGoal(target_x, target_y, body_yaw);
                                                    }
                                                }
                                            }
                                        }
                                        sum_weighted_x = 0.0; sum_weighted_y = 0.0; sum_weights = 0.0;
                                        agg_count = 0; agg_window_start = current_time;
                                    }
                                }
                            }
                            memmove(buf, buf + packet_length, buf_len - packet_length); buf_len -= packet_length;
                        }
                    }
                } else if (buf_len > 200) buf_len = 0;
            }
        }
    }
};

int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    setlocale(LC_ALL, "");
    auto node = std::make_shared<UwbTrackNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}