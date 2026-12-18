#include <QDateTime>
#include <QCoreApplication>
#include <QSignalBlocker>
#include <array>
#include <cmath>
#include <QCheckBox>
#include <QGridLayout>
#include <QImage>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <QLabel>
#include <QPushButton>
#include <QScrollArea>
#include <QSlider>
#include <QTimer>
#include <QVBoxLayout>
#include <rviz_common/panel.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/display_group.hpp>
#include <rviz_common/view_manager.hpp>
#include <rviz_common/view_controller.hpp>
#include <rviz_common/properties/vector_property.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/int32.hpp>
#include <std_srvs/srv/trigger.hpp>

namespace grasp_control {
using Trigger = std_srvs::srv::Trigger;
using Text = std_msgs::msg::String;
using Image = sensor_msgs::msg::Image;
using Index = std_msgs::msg::Int32;

class Panel : public rviz_common::Panel {
  Q_OBJECT
  rclcpp::Node::SharedPtr node_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  rclcpp::Subscription<Text>::SharedPtr status_;
  rclcpp::Subscription<Image>::SharedPtr live_, frozen_;
  rclcpp::Publisher<Index>::SharedPtr selection_;
  std::array<rclcpp::Client<Trigger>::SharedPtr,6> clients_;
  std::array<QPushButton*,6> buttons_;
  QLabel *round_, *info_, *message_, *feedback_, *metrics_, *rank_, *saved_;
  QLabel *startup_;
  QWidget *displayControls_;
  QSlider *slider_;
  QCheckBox *liveCloud_;
  QTimer timer_;
  QJsonObject state_;
  qint64 last_ = 0, sent_ = 0;
  bool pending_ = false;

  void focus(int view) {
    auto *camera = getDisplayContext()->getViewManager()->getCurrent();
    if (!camera) return;
    auto *f = dynamic_cast<rviz_common::properties::VectorProperty*>(camera->subProp("Focal Point"));
    if (!f) return;
    const auto a = state_["focus"].toArray();
    Ogre::Vector3 point(.12, -.15, .32);
    if (view == 1 && a.size() == 3) point = Ogre::Vector3(a[0].toDouble(),a[1].toDouble(),a[2].toDouble());
    if (view == 2) point = Ogre::Vector3(.12,0,.32);
    f->setVector(point);
    camera->subProp("Distance")->setValue(view == 1 ? .48 : view == 2 ? 1.32 : 1.64);
    camera->subProp("Yaw")->setValue(view == 1 ? 2.58 : 3.65);
    camera->subProp("Pitch")->setValue(view == 1 ? .28 : .38);
  }

  void toggle(const QString &name, bool enabled) {
    auto *root = getDisplayContext()->getRootDisplayGroup();
    for(int i=0;i<root->numDisplays();++i) {
      auto *d = root->getDisplayAt(i);
      if(d->getName() == name) d->setEnabled(enabled);
    }
  }

  void updateUi() {
    const qint64 now = QDateTime::currentMSecsSinceEpoch();
    if(pending_ && now-sent_>4000) pending_=false;
    const bool online = now-last_ < 3000;
    const int count=state_["kept"].toInt();
    const bool sim = state_["simulation"].toBool();
    const bool ready = online && (!sim || state_["system_ready"].toBool());
    const bool idle = ready && !pending_ && !state_["busy"].toBool();
    displayControls_->setEnabled(ready);
    startup_->setVisible(sim && online);
    const bool zero = state_["at_zero"].toBool();
    buttons_[5]->setVisible(sim);
    buttons_[2]->setVisible(!sim);
    liveCloud_->setVisible(sim);
    buttons_[1]->setText(sim ? "轨迹规划与执行" : "轨迹规划");
    bool available[] = {state_["camera"].toBool() && (!sim || zero),
                         count>0 && (!sim || state_["can_execute"].toBool()), state_["planned"].toBool(),
                         state_["has_frame"].toBool(),state_["active"].toBool(),state_["can_home"].toBool()};
    for(int i=0;i<6;++i) buttons_[i]->setEnabled(idle && available[i] && clients_[i]->service_is_ready());
    slider_->setEnabled(idle && count>1);
    if (!online) message_->setText("正在连接流程节点…");
  }

  void state(const Text &msg) {
    state_=QJsonDocument::fromJson(QByteArray::fromStdString(msg.data)).object();
    last_=QDateTime::currentMSecsSinceEpoch();
    auto str=[&](const char* k){return state_[k].toString();};
    auto num=[&](const char* k){return state_[k].toInt();};
    if (state_["simulation"].toBool()) {
      const bool ready = state_["system_ready"].toBool();
      const bool failed = state_["warmup_failed"].toBool();
      const QString text = failed ? "预热失败" : ready ? "系统就绪" : "正在初始化";
      if (startup_->text() != text) {
        startup_->setText(text);
        startup_->setStyleSheet(failed ? "color:#ff8c84;" :
                                ready ? "color:#65decd;" : "color:#f5c875;");
      }
    }
    round_->setText(QString("第 %1 轮").arg(num("id"),3,10,QChar('0')));
    message_->setText(str("status"));
    feedback_->setText(str("feedback"));
    info_->setText(str("camera_status"));
    metrics_->setText(QString("目标点   %1     ·     候选   %2     ·     保留   %3")
                       .arg(num("points")).arg(num("raw")).arg(num("kept")));
    saved_->setText(str("path").isEmpty() ? (state_["simulation"].toBool() ? "Isaac 仿真  ·  规划成功后自动执行" : "仅在本机保存  ·  不下发运动指令") : "已保存  "+str("path").section('/',-1));
    saved_->setToolTip(str("path"));
    if (!slider_->isSliderDown()) {
      QSignalBlocker block(slider_);
      slider_->setMaximum(std::max(1,num("kept")));
      slider_->setValue(std::max(1,num("rank")));
    }
    rank_->setText(num("kept")?QString("抓取 #%1 / %2     评分 %3").arg(num("rank")).arg(num("kept"))
                  .arg(state_["score"].toDouble(),0,'f',3):"等待抓取候选");
    updateUi();
  }

  void request(int i) {
    if(!buttons_[i]->isEnabled() || pending_ || !clients_[i]->service_is_ready())return;
    pending_=true;
    sent_=QDateTime::currentMSecsSinceEpoch();
    updateUi();
    clients_[i]->async_send_request(std::make_shared<Trigger::Request>(),
      [this](rclcpp::Client<Trigger>::SharedFuture result){
        pending_=false;
        if(!result.get()->success) message_->setText(QString::fromStdString(result.get()->message));
      });
  }

  rclcpp::Subscription<Image>::SharedPtr preview(const char* name,QLabel *label,bool latch) {
    auto qos=rclcpp::QoS(1);
    if(latch) qos.transient_local(); else qos.best_effort();
    return node_->create_subscription<Image>(std::string("/grasp_control/")+name,qos,
      [label](const Image &m){
        if(!m.width || !m.height) {label->clear();label->setText("等待识别");return;}
        if(m.encoding!="bgr8"||m.step<m.width*3||m.data.size()<m.step*m.height)return;
        QImage img(m.data.data(),m.width,m.height,m.step,QImage::Format_RGB888);
        label->setPixmap(QPixmap::fromImage(img.rgbSwapped()).scaled(label->size(),Qt::KeepAspectRatio,Qt::SmoothTransformation));
      });
  }

public:
  ~Panel() override {
    timer_.stop();
    executor_.remove_node(node_);
  }

  explicit Panel(QWidget *parent=nullptr):rviz_common::Panel(parent) {
    auto *outer=new QVBoxLayout(this);
    outer->setContentsMargins(0,0,0,0);
    auto *scroll=new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    outer->addWidget(scroll);
    auto *body=new QWidget;
    body->setObjectName("workcell");
    scroll->setWidget(body);
    setMinimumWidth(352);
    body->setStyleSheet(R"(
      QWidget#workcell{background:#15202b;}
      QLabel,QCheckBox{color:#e4edf6;font-size:13px;}
      QLabel#headline{font-size:20px;font-weight:bold;}
      QLabel#round{color:#65decd;font-weight:bold;font-size:15px;}
      QLabel#muted{color:#a8bdcf;font-size:12px;}
      QLabel#note{background:#213344;border-radius:6px;padding:9px;color:#d4eafa;}
      QLabel#image{background:#0b131d;color:#8799ab;border-radius:5px;}
      QPushButton{background:#30465b;color:#eff6ff;border:1px solid #496279;
        border-radius:5px;min-height:32px;padding:1px 7px;font-size:13px;}
      QPushButton:hover{background:#426079;}
      QPushButton#primary{background:#44d1b5;color:#102731;font-weight:bold;font-size:15px;min-height:40px;}
      QPushButton#primary:hover{background:#7ce4cf;}
      QPushButton#save{background:#235c86;font-weight:bold;}
      QPushButton:disabled,QPushButton#primary:disabled,QPushButton#save:disabled{background:#22303f;color:#788da2;border-color:#314252;}
      QSlider::groove:horizontal{height:4px;background:#415569;border-radius:2px;}
      QSlider::handle:horizontal{background:#59d6be;width:14px;border-radius:7px;margin:-5px 0;}
    )");
    auto *v=new QVBoxLayout(body);
    v->setContentsMargins(14,14,14,14);v->setSpacing(10);
    auto label=[](QString text,const char *style="muted"){
      auto *l=new QLabel(text);l->setObjectName(style);l->setTextFormat(Qt::PlainText);return l;
    };
    auto *top=new QHBoxLayout;
    top->addWidget(label("抓取工作台","headline"));top->addStretch();
    top->addWidget(startup_=label(""));startup_->hide();
    top->addWidget(round_=label("第 000 轮","round"));v->addLayout(top);
    v->addWidget(info_=label("正在连接相机…"));
    auto *images=new QGridLayout;
    QLabel* panes[2];
    for(int i=0;i<2;++i){
      auto *l=panes[i]=label(i?"等待识别":"等待相机","image");
      l->setAlignment(Qt::AlignCenter);l->setMinimumSize(138,110);
      l->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Fixed);l->setFixedHeight(120);
      images->addWidget(l,0,i);images->addWidget(label(i?"本轮分割":"相机预览"),1,i);
      images->setColumnStretch(i,1);
    }
    v->addLayout(images);
    const char *captions[]={"识别分割  ·  新一轮","轨迹规划","轨迹预览","保存本轮","清空显示","回到初始位姿  ·  六轴归零"};
    for(int i=0;i<6;++i){
      auto *b=buttons_[i]=new QPushButton(captions[i]); b->setEnabled(false);
      connect(b,&QPushButton::clicked,this,[this,i](){request(i);});
    }
    buttons_[0]->setObjectName("primary");buttons_[3]->setObjectName("save");
    v->addWidget(buttons_[5]);buttons_[5]->hide();
    v->addWidget(buttons_[0]);
    v->addWidget(message_=label("正在加载…","note"));message_->setWordWrap(true);
    v->addWidget(metrics_=label("目标点   0     ·     候选   0     ·     保留   0","data"));
    v->addWidget(rank_=label("等待抓取候选"));
    slider_=new QSlider(Qt::Horizontal);slider_->setRange(1,1);slider_->setEnabled(false);
    connect(slider_,&QSlider::valueChanged,this,[this](int value){
      Index i;i.data=value;selection_->publish(i);
    });
    v->addWidget(slider_);
    displayControls_=new QWidget;
    displayControls_->setEnabled(false);
    auto *displayLayout=new QVBoxLayout(displayControls_);
    displayLayout->setContentsMargins(0,0,0,0);
    auto *layers=new QGridLayout;
    int j=0;
    for(auto name:QStringList{"机械臂","目标点云","抓取位姿","夹爪模型","规划轨迹","参考网格"}){
      auto *box=new QCheckBox(name);box->setChecked(true);
      connect(box,&QCheckBox::toggled,this,[this,name](bool enabled){toggle(name,enabled);});
      layers->addWidget(box,j/3,j%3);++j;
    }
    liveCloud_=new QCheckBox("实时相机点云");
    liveCloud_->setChecked(true);liveCloud_->hide();
    connect(liveCloud_,&QCheckBox::toggled,this,[this](bool on){toggle("实时相机点云",on);});
    layers->addWidget(liveCloud_,2,0,1,3);
    displayLayout->addLayout(layers);
    auto *views=new QHBoxLayout;
    for(int i=0;i<3;++i){
      auto *button=new QPushButton(QStringList{"全景","目标特写","机械臂"}[i]);
      connect(button,&QPushButton::clicked,this,[this,i](){focus(i);});
      views->addWidget(button);
    }
    displayLayout->addLayout(views);
    v->addWidget(displayControls_);
    v->addWidget(feedback_=label("等待关节和标定信息"));feedback_->setWordWrap(true);
    auto *actions=new QGridLayout;
    for(int i=0;i<4;++i) actions->addWidget(buttons_[1+i],i/2,i%2);
    v->addLayout(actions);
    auto *hint=label("金色为当前抓取，青框为夹持区。可关闭夹爪模型查看内部点云。");
    hint->setWordWrap(true);
    v->addWidget(hint);
    saved_=label("仅在本机保存  ·  不下发运动指令");saved_->setWordWrap(true);
    v->addWidget(saved_);v->addStretch();
    node_=std::make_shared<rclcpp::Node>("grasp_panel",rclcpp::NodeOptions().use_global_arguments(false));
    executor_.add_node(node_);
    const char *services[]={"recognize","plan","preview","save","clear","home"};
    for(int i=0;i<6;++i) clients_[i]=node_->create_client<Trigger>(std::string("/grasp_control/")+services[i]);
    selection_=node_->create_publisher<Index>("/grasp_control/select",1);
    status_=node_->create_subscription<Text>("/grasp_control/status",rclcpp::QoS(1).transient_local(),
      [this](const Text &msg){state(msg);});
    live_=preview("live",panes[0],false);frozen_=preview("overlay",panes[1],true);
    connect(&timer_,&QTimer::timeout,this,[this](){executor_.spin_some();updateUi();});
    // Release the cloud and marker render resources while RViz's scene is still alive.
    connect(QCoreApplication::instance(), &QCoreApplication::aboutToQuit, this, [this](){
      timer_.stop();
      if (!getDisplayContext() || !state_["simulation"].toBool()) return;
      auto *group = getDisplayContext()->getRootDisplayGroup();
      if (group) group->reset();
    });
    timer_.start(40);
  }

};
}
PLUGINLIB_EXPORT_CLASS(grasp_control::Panel, rviz_common::Panel)
#include "panel.moc"
