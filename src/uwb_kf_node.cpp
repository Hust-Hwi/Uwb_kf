#include <iostream>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <cstring>
#include <cmath>
#include <thread>
#include <Eigen/Dense>

#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"

using namespace Eigen;

class KalmanFilter2D {
public:
    double dt;
    // 状态向量 4D: [x, y, vx, vy]^T (二维空间的位置与速度)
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
        //待调参R矩阵与Q矩阵,R目前是很粗略的估计
        //这里的初始 R 矩阵设置为了较小的值，因为它很快会在主循环中被 update_R_matrix 动态覆盖
        R = Matrix2d::Identity() * 500.0; 
        
        double q_pos = 1.0;    
        double q_vel = 10.0;   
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

            double q_pos = 1.0; 
            double q_vel = 100.0; 
            Q(0, 0) = q_pos * dt;
            Q(1, 1) = q_pos * dt;
            Q(2, 2) = q_vel * dt;
            Q(3, 3) = q_vel * dt;
        }
    }
    //R矩阵随距离增加而增加的更新函数（尚未使用，视工作区间选择开启）
    //R11=(sigmar*costheta)^2+(r*sigmatheta*sintheta)^2
    //R22=(sigmar*sintheta)^2+(r*sigmatheta*costheta)^2
    //R12=(sigmar^2-r^2*sigamatheta^2)*sintheta*costheta
    //R21=R12
    //cale_factor 参数，默认值为 20.0，用于将物理计算的微小方差放大到卡尔曼滤波所需的工程信任量级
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

class UwbKfNode : public rclcpp::Node {
public:
    UwbKfNode() : Node("uwb_kf_node") {
        raw_pub_ = this->create_publisher<geometry_msgs::msg::PointStamped>("uwb/raw_pose", 10);
        gated_pub_ = this->create_publisher<geometry_msgs::msg::PointStamped>("uwb/gated_pose", 10);
        filtered_pub_ = this->create_publisher<geometry_msgs::msg::PointStamped>("uwb/filtered_pose", 10);
        aggregated_pub_ = this->create_publisher<geometry_msgs::msg::PointStamped>("uwb/aggregated_pose", 10);
        //监听端口名字
        serial_fd_ = init_serial("/dev/uwb");
        if (serial_fd_ < 0) {
            RCLCPP_ERROR(this->get_logger(), "无法打开串口 /dev/uwb");
            throw std::runtime_error("Serial port error");
        }

        RCLCPP_INFO(this->get_logger(), "节点已启动，发布话题: raw, gated, filtered (高频) 以及 aggregated_pose (1Hz 指数加权)");
        serial_thread_ = std::thread(&UwbKfNode::serial_read_loop, this);
    }

    ~UwbKfNode() {
        if (serial_fd_ >= 0) close(serial_fd_);
        if (serial_thread_.joinable()) serial_thread_.join();
    }

private:
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr raw_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr gated_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr filtered_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr aggregated_pub_; 
    
    int serial_fd_;
    std::thread serial_thread_;

    int init_serial(const char* portname) {
        int fd = open(portname, O_RDWR | O_NOCTTY | O_SYNC);
        if (fd < 0) return -1;
        struct termios tty;
        if (tcgetattr(fd, &tty) != 0) return -1;
        cfsetospeed(&tty, B115200);
        cfsetispeed(&tty, B115200);
        tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8;
        tty.c_iflag &= ~IGNBRK;
        tty.c_lflag = 0; tty.c_oflag = 0;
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
        double last_valid_x = 0, last_valid_y = 0;
        auto last_valid_time = this->now();
        auto last_time = this->now();
        int consecutive_rejects = 0;
        
        //粗滤波参数，最大速度限制与最大允许舍弃点数量（超过此数量接受目标发生了快速位移）
        //最大允许舍弃点类似于最大允许被遮挡时间，/40为时间
        const double MAX_SPEED_CM_S = 200.0;
        const int MAX_REJECT_COUNT = 40;
        
        uint8_t buf[256];
        int buf_len = 0;

        double sum_weighted_x = 0.0;
        double sum_weighted_y = 0.0;
        double sum_weights = 0.0;
        int agg_count = 0;
        auto agg_window_start = this->now();
        //滑动平均参数，分别为滑动窗口时间与最大值（exp(0)->exp(EXP_WEIGHT_FACTOR*AGG_WINDOW_SEC))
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
                                
                                double raw_x = distance * std::cos(azimuth * M_PI / 180.0);
                                double raw_y = distance * std::sin(azimuth * M_PI / 180.0);
                                auto current_time = this->now();
                                
                                geometry_msgs::msg::PointStamped msg_raw;
                                msg_raw.header.stamp = current_time;
                                msg_raw.header.frame_id = "uwb_base_link";
                                msg_raw.point.x = std::round(raw_x) / 100.0;
                                msg_raw.point.y = std::round(raw_y) / 100.0;
                                raw_pub_->publish(msg_raw);

                                double dt = (current_time - last_time).seconds();
                                last_time = current_time;
                                kf.update_dt(dt);
                                kf.predict(); 
                                
                                bool is_valid = true;
                                if (kf.is_initialized) {
                                    double dt_valid = (current_time - last_valid_time).seconds();
                                    if (dt_valid > 0) {
                                        double dist_change = std::hypot(raw_x - last_valid_x, raw_y - last_valid_y);
                                        double speed = dist_change / dt_valid;
                                        if (speed > MAX_SPEED_CM_S) {
                                            if (consecutive_rejects < MAX_REJECT_COUNT) {
                                                consecutive_rejects++;
                                                is_valid = false;
                                            } else {
                                                kf.is_initialized = false;
                                                consecutive_rejects = 0;
                                                is_valid = true;
                                            }
                                        }
                                    }
                                }
                                
                                if (is_valid) {
                                    last_valid_x = raw_x; last_valid_y = raw_y;
                                    last_valid_time = current_time;
                                    consecutive_rejects = 0;

                                    geometry_msgs::msg::PointStamped msg_gated = msg_raw;
                                    gated_pub_->publish(msg_gated);
                                    
                                    // 【AI新增注释】：在此处调用 R 矩阵更新函数。根据当前的 raw_x 和 raw_y 动态调整观测协方差
                                    // 传入 5.0 (5cm测距误差), 3.0 (3度测角误差), 以及 20.0 的缩放比例常数
                                    kf.update_R_matrix(raw_x, raw_y, 5.0, 3.0, 20.0);

                                    Vector2d z(raw_x, raw_y);
                                    Vector4d state = kf.update(z);
                                    
                                    double filtered_x_m = std::round(state(0)) / 100.0;
                                    double filtered_y_m = std::round(state(1)) / 100.0;
                                    
                                    geometry_msgs::msg::PointStamped msg_filt;
                                    msg_filt.header.stamp = current_time;
                                    msg_filt.header.frame_id = "uwb_base_link";
                                    msg_filt.point.x = filtered_x_m; 
                                    msg_filt.point.y = filtered_y_m; 
                                    filtered_pub_->publish(msg_filt);

                                    // 计算指数权重并累加
                                    // 获取当前数据点距离窗口起点的相对时间差 (0.0 ~ 1.0 秒)权重呈指数级增加
                                    double t_offset = (current_time - agg_window_start).seconds();
                                    double weight = std::exp(EXP_WEIGHT_FACTOR * t_offset);

                                    sum_weighted_x += filtered_x_m * weight;
                                    sum_weighted_y += filtered_y_m * weight;
                                    sum_weights += weight;
                                    agg_count++;

                                    // 检查是否到达 1.0 秒发布时间
                                    if (t_offset >= AGG_WINDOW_SEC) {
                                        if (agg_count > 0 && sum_weights > 0.0) {
                                            geometry_msgs::msg::PointStamped msg_agg;
                                            msg_agg.header.stamp = current_time;
                                            msg_agg.header.frame_id = "uwb_base_link";
                                            
                                            // 加权平均数 = (x1*w1 + x2*w2 + ...) / (w1 + w2 + ...)
                                            msg_agg.point.x = sum_weighted_x / sum_weights;
                                            msg_agg.point.y = sum_weighted_y / sum_weights;
                                            
                                            aggregated_pub_->publish(msg_agg);
                                        }
                                        
                                        // 重置窗口参数，开启下一个 1 秒
                                        sum_weighted_x = 0.0;
                                        sum_weighted_y = 0.0;
                                        sum_weights = 0.0;
                                        agg_count = 0;
                                        agg_window_start = current_time;
                                    }
                                }
                            }
                            memmove(buf, buf + packet_length, buf_len - packet_length);
                            buf_len -= packet_length;
                        }
                    }
                } else if (buf_len > 200) buf_len = 0;
            }
        }
    }
};

int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<UwbKfNode>());
    rclcpp::shutdown();
    return 0;
}