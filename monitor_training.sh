#!/bin/bash
# Monitor training progress for FER2013 Expression Encoder

echo "================================================================================"
echo "       TRAINING MONITOR - Expression Encoder on FER2013"
echo "================================================================================"
echo ""

# Check if training process is running
PID=$(ps aux | grep "train_on_fer2013.py" | grep -v grep | awk '{print $2}')

if [ -z "$PID" ]; then
    echo "❌ Training process not found!"
    echo ""
    echo "To restart training:"
    echo "  cd /Users/kundan/PROJECTS/GPES"
    echo "  source venv/bin/activate"
    echo "  nohup python scripts/train_on_fer2013.py --epochs 50 --batch_size 32 --learning_rate 0.001 > training_output.log 2>&1 &"
else
    echo "✅ Training is RUNNING (PID: $PID)"
    echo ""
fi

echo "================================================================================"
echo "TRAINING OUTPUT (Last 30 lines)"
echo "================================================================================"
tail -30 training_output.log 2>/dev/null || echo "No output yet..."

echo ""
echo "================================================================================"
echo "QUICK COMMANDS"
echo "================================================================================"
echo "  • Watch live:     tail -f training_output.log"
echo "  • Check progress: bash monitor_training.sh"
echo "  • Stop training:  kill $PID"
echo "  • View checkpoints: ls -lh checkpoints/expression_encoder_fer2013/*/checkpoint_*.pth"
echo "================================================================================"
