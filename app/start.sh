#!/bin/bash
# Start "Ask your data" on coral-01 and open it to phones on this Mac's Wi-Fi.
# Usage: app/start.sh [code]    (or set EDA_CODE; otherwise a random 6-digit code)
# The phone opens http://<this Mac's Wi-Fi address>:8090/?code=<code> once; the page keeps the code.
set -u
CODE="${1:-${EDA_CODE:-$(printf %06d $(( (RANDOM * 32768 + RANDOM) % 1000000 )))}}"; BOARD=root@192.168.2.2; PORT=8090
ssh "$BOARD" "ps | grep '[p]ython /home/root/exp/eda/app/server.py' | awk '{print \$1}' | xargs -r kill; sleep 2
  cd /home/root/sl2610-examples/app_utils/torq_examples/EmbeddingGemma-2 && . ../../../.venv/bin/activate &&
  export PYTHONPATH=/home/root/torqfix:\$PYTHONPATH && : > /home/root/exp/eda/app/server.out &&
  EDA_CODE=$CODE setsid nohup python /home/root/exp/eda/app/server.py --eda /home/root/exp/eda --port $PORT \
    > /home/root/exp/eda/app/server.out 2> /home/root/exp/eda/app/server.err < /dev/null &"
echo "Loading the model on the board (about 20 s)..."
until ssh "$BOARD" "grep -q ready /home/root/exp/eda/app/server.out || grep -q Traceback /home/root/exp/eda/app/server.err"; do sleep 3; done
ssh "$BOARD" "cat /home/root/exp/eda/app/server.out; grep -A5 Traceback /home/root/exp/eda/app/server.err | tail -n 5"
pkill -f "L 0.0.0.0:$PORT:127.0.0.1:$PORT" 2>/dev/null
ssh -f -N -g -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "0.0.0.0:$PORT:127.0.0.1:$PORT" "$BOARD"
IP=$(ipconfig getifaddr en0 || ipconfig getifaddr en1)
echo "Open on your phone (same Wi-Fi): http://$IP:$PORT/?code=$CODE"
