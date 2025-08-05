python -m venv venv
sleep 5
source /home/sdt/workspace/mlmv/greetings_module/venv/bin/activate
sleep 1
pip install -r requirements.txt
gdown https://drive.google.com/uc?id=1RiLHV-c0E209O4HZyJ7725oCiYpxcwKG
unzip weights.zip
rm -rf weights.zip 
mkdir logs
sudo cp /home/sdt/workspace/mlmv/greetings_module/greetings_module.service /etc/systemd/system/
sudo systemctl enable greetings_module.service
sudo systemctl start greetings_module.service
echo "설치 완료!"
