# Mobile Web Controller Status

目标：把现有 A1 RL WiFi GUI 控制流程做成手机可用的 HTML 控制台。手机连接 A1 WiFi 后，打开机载电脑网页即可控制。

## 已完成

- 新增 `tools/a1_rl_mobile_web.py`
  - 运行在机载电脑本地的 HTTP 控制台。
  - 手机访问网页后可用触摸摇杆、WASD/QE 风格按住按钮控制 `vx/vy/wz`。
  - 启动按钮走同一套安全流程：命令归零、停止旧 runtime、关闭 `A1_sport`、preflight、LowState dry-run 检查、启动起立和推理 runtime。
  - 手机页面隐藏、关闭或本机按 `Esc` 时会主动发送归零；runtime 仍由 `A1_RL_TELEOP_TIMEOUT_SEC` 做最终超时归零。
  - 状态接口会显示 teleop 文件实际命令，并在发现外部写入覆盖 Web 命令时提示。
- 新增 `scripts/32_a1_rl_mobile_web.sh`
  - 默认监听 `0.0.0.0:8088`。
- 已更新本地文档：
  - `README.md`
  - `docs/REAL_A1_RL_POLICY_DEPLOY.md`
  - `docs/REAL_A1_RL_INFERENCE_FLOW.md`
- 本地检查已通过：
  - `python3 -m py_compile tools/a1_rl_mobile_web.py`
  - `bash -n scripts/32_a1_rl_mobile_web.sh`
  - `python3 tools/a1_rl_mobile_web.py --self-test`
  - 本地临时启动后请求 `/api/status` 成功。
- 已同步到机载电脑 `/home/unitree/A1_Base-a1-pace`。
- 已在机载电脑上跑：
  - `python3 -m py_compile tools/a1_rl_mobile_web.py`
  - `bash -n scripts/32_a1_rl_mobile_web.sh`
  - `python3 tools/a1_rl_mobile_web.py --self-test`
- 已在机载电脑上启动 Web 服务，监听 `0.0.0.0:8088`。
- 已从本机通过 WiFi 请求 `http://192.168.123.161:8088/` 和 `/api/status` 成功。

## 当前运行方式

当前机载电脑用 `nohup` 后台运行：

```bash
cd /home/unitree/A1_Base-a1-pace
nohup bash scripts/32_a1_rl_mobile_web.sh > /tmp/a1_rl_mobile_web.log 2>&1 &
```

查看状态：

```bash
pgrep -af '[a]1_rl_mobile_web.py'
tail -f /tmp/a1_rl_mobile_web.log
```

手机连接 A1 WiFi 后打开：

```text
http://192.168.123.161:8088/
```

## 使用前检查

当前本机桌面端 `tools/a1_rl_wifi_stand_gui.py` 仍在运行时，它也会每 0.25 s 写 `/tmp/a1_rl_teleop_cmd.txt`。使用手机 Web 遥控前，应先关闭桌面 WiFi GUI，否则两个控制端会互相覆盖速度命令。

第一次测试只看页面状态和“归零”命令，不点“起立/推理”。确认页面可连后，再在机器狗受支撑、急停/断电可用的条件下测试启动流程。

## 待办

- 还没有决定是否做成长期后台服务，例如 `tmux`/`systemd`。目前远端用 `nohup` 后台运行。
- 还没有从手机浏览器实测触摸摇杆。
- 当前手机 Web 控制台没有登录鉴权；它假设只在 A1 私有 WiFi 内使用。不要暴露到其它网络。

## 重新部署步骤

1. 连接 A1 WiFi，确认：

```bash
ping -I wlp5s0 -c 2 192.168.123.161
ssh -o ProxyCommand='python3 /home/cb/gogo-learn/tools/ssh_bind_interface_proxy.py wlp5s0 %h %p' \
  -o StrictHostKeyChecking=no unitree@192.168.123.161 'echo ok'
```

2. 同步文件：

```bash
scp -o ProxyCommand='python3 /home/cb/gogo-learn/tools/ssh_bind_interface_proxy.py wlp5s0 %h %p' \
  -o StrictHostKeyChecking=no \
  /home/cb/A1_Base/tools/a1_rl_mobile_web.py \
  /home/cb/A1_Base/scripts/32_a1_rl_mobile_web.sh \
  /home/cb/A1_Base/README.md \
  /home/cb/A1_Base/docs/REAL_A1_RL_POLICY_DEPLOY.md \
  /home/cb/A1_Base/docs/REAL_A1_RL_INFERENCE_FLOW.md \
  unitree@192.168.123.161:/tmp/
```

3. 在机载电脑安装到项目目录并检查：

```bash
cd /home/unitree/A1_Base-a1-pace
mv /tmp/a1_rl_mobile_web.py tools/a1_rl_mobile_web.py
mv /tmp/32_a1_rl_mobile_web.sh scripts/32_a1_rl_mobile_web.sh
mv /tmp/README.md README.md
mv /tmp/REAL_A1_RL_POLICY_DEPLOY.md docs/REAL_A1_RL_POLICY_DEPLOY.md
mv /tmp/REAL_A1_RL_INFERENCE_FLOW.md docs/REAL_A1_RL_INFERENCE_FLOW.md
chmod +x scripts/32_a1_rl_mobile_web.sh
python3 -m py_compile tools/a1_rl_mobile_web.py
bash -n scripts/32_a1_rl_mobile_web.sh
python3 tools/a1_rl_mobile_web.py --self-test
```

4. 启动手机控制台：

```bash
cd /home/unitree/A1_Base-a1-pace
bash scripts/32_a1_rl_mobile_web.sh
```
