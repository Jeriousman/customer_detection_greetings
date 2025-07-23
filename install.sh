python -m venv venv
sleep 5
source /home/sdt/worksapce/mlmv/greetings_module/venv/bin/activate
sleep 1
pip install -r requirements.txt
gdown https://drive.google.com/uc?id=1AGOd1RISJd0MqLA34XhsqolVUN_y12jP
unzip weights.zip
mkdir logs
sudo cp /home/sdt/worksapce/mlmv/greetings_module/greetings_module.service /etc/systemd/system/
sudo systemctl enable greetings_module.service
sudo systemctl start greetings_module.services
echo "설치 완료!"
