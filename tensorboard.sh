screen -dmS tensorboard_session bash -c "
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate env_isaaclab
    tensorboard --logdir runs/ --port 6011
"
