# Ultralytics YOLO 🚀, AGPL-3.0 license
import traceback
import time
from urllib.parse import urlparse
import cv2
import logging
from logging.handlers import TimedRotatingFileHandler
import numpy as np
import torch
import json

from ultralytics import YOLO
from ultralytics.data.loaders import get_best_youtube_url
from ultralytics.utils.plotting import Annotator
from ultralytics.utils.torch_utils import select_device

# gemma3 #
from PIL import Image
from transformers import pipeline
import os
import datetime

# distance #
import matplotlib.pyplot as plt
import ssl

# mqtt #
import paho.mqtt.client as mqtt
import xml.etree.ElementTree as ET

tree = ET.parse('./configs/config_mq.xml')
root = tree.getroot()
booth_id = root.find('booth_id').text
TOPIC = root.find('topic').text
HOST = root.find('mqtt_url').text
PORT = int(root.find('port').text)
# CA_FILE = "./rootCa.crt"
# CRT_FILE = "./server.crt"
# KEY_FILE = "./server.key"

###############################################
#               Logger Setting                #
###############################################
logger = logging.getLogger()
logger.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

log_fileHandler = logging.handlers.RotatingFileHandler(
    filename=f"./logs/inference_greeting.log",
    maxBytes=1024000,
    backupCount=3,
    mode='a')

log_fileHandler.setFormatter(formatter)
logger.addHandler(log_fileHandler)

# 2주동안 결과 보관용 로그
# 핸들러 설정: 하루마다 새 파일 생성, 14개까지만 보관 (즉, 2주)
handler = TimedRotatingFileHandler(
    filename='./logs/greeting_result_storage.log',
    when='midnight',
    interval=1,
    backupCount=14,
    encoding='utf-8',
    utc=False,  # 한국 시간 쓰려면 False

)
formatter_storage = logging.Formatter('%(message)s')  # 메시지만 출력
handler.setFormatter(formatter_storage)

logger_storage = logging.getLogger("Result")
logger_storage.setLevel(logging.INFO)
logger_storage.addHandler(handler)


# gemma3 model load 
torch._dynamo.config.disable = True
model_path = "./weights"

pipe = pipeline(
    "image-text-to-text",
    model=model_path,
    device="cuda:0",
    torch_dtype=torch.bfloat16
    )

# for model config #
class Config_model:
    def __init__(self):
        with open('./configs/config_hello.json', 'r') as f:
            data = json.load(f)
        self.device = data['device']
        logger.info(f"device: {self.device}")
        print(f"device: {self.device}")
        self.output_dir = data["output_dir"]


def crop_and_pad(frame, box, margin_percent):
    """Crop box with margin and take square crop from frame."""
    x1, y1, x2, y2 = map(int, box)
    w, h = x2 - x1, y2 - y1

    # Add margin
    margin_x, margin_y = int(w * margin_percent / 100), int(h * margin_percent / 100)
    x1, y1 = max(0, x1 - margin_x), max(0, y1 - margin_y)
    x2, y2 = min(frame.shape[1], x2 + margin_x), min(frame.shape[0], y2 + margin_y)

    # Take square crop from frame
    size = max(y2 - y1, x2 - x1)
    center_y, center_x = (y1 + y2) // 2, (x1 + x2) // 2
    half_size = size // 2
    square_crop = frame[
        max(0, center_y - half_size) : min(frame.shape[0], center_y + half_size),
        max(0, center_x - half_size) : min(frame.shape[1], center_x + half_size),
    ]

    return cv2.resize(square_crop, (224, 224), interpolation=cv2.INTER_LINEAR)


def cam_load():
    cam_list = ["/dev/v4l/by-path/pci-0000:00:14.0-usb-0:1.3:1.0-video-index0"]
    logger.info(f'cam list: {cam_list}')
    print(f'cam list: {cam_list}')

    for idx, camera in enumerate(cam_list):
        cap = cv2.VideoCapture(camera)
        # 카메라 연결 확인
        if not cap.isOpened():
            logger.info(f"#{idx}, {camera}: Failed ")
            print(f"#{idx}, {camera}: Failed ")
        else:
            logger.info(f"#{idx}, {camera}: Success!")
            print(f"#{idx}, {camera}: Success!")
            cap.release()
            return camera
        cap.release()

    return False


def distance_person(frame, annotator, results, infos, config):
    if results.boxes.id is not None:
        labels= []
        boxes = results.boxes.xyxy.cpu()
        track_ids = results.boxes.id.int().cpu().tolist()
        clss = results.boxes.cls.cpu().tolist()
        center_point = infos['center_point']
        pixel_per_meter = infos['pixel_per_meter']
        txt_color = infos['txt_color']
        txt_background = infos['txt_background']
        bbox_clr = infos['bbox_clr']
        distance_list = []

        for box, track_id, cls in zip(boxes, track_ids, clss):
            annotator.box_label(box, label=str(track_id), color=bbox_clr)
            # x1은 가로 중앙, y1은 세로 가장 아래. 발 위치를 기준으로 거리를 재야 키에 영향을 받지 않음.
            x1, y1 = int((box[0] + box[2]) // 2), int(box[3])
            cv2.arrowedLine(annotator.im, center_point, (x1, y1), bbox_clr, thickness=2,tipLength=0.05)
            
            distance = (center_point[1] - y1) / pixel_per_meter

            text_size, _ = cv2.getTextSize(f"{track_id}_{distance:.2f}m", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (int(box[0]), int(box[1]) - text_size[1] - 10), (int(box[0]) + text_size[0] + 10, int(box[1])), txt_background, -1)
            cv2.putText(frame, f"{track_id}_{distance:.2f}m", (int(box[0]), int(box[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt_color, 2)
            distance_list.append(round(distance, 3))

        return distance_list
    else:
        return None


def on_connect(client, userdata, flags, rc):
    if rc ==0:
        logger.info("connected OK")
    else:
        logger.info("Bad connection Returned code=", rc)

def on_disconnect(client, userdata, flags, rc=0):
    logger.info(srt(rc))

def on_publish(client, userdata, mid):
    print("In on_pub callback mid= ", mid)

def run(weights: str = "yolo11s.pt", device: str = "cuda:0"):
    # for MQTT init #
    try:
        client = mqtt.Client()
        # test 할때만 인증서 설정
        #client.tls_set(
        #    ca_certs=CA_FILE,
        #    certfile=CRT_FILE,
        #    keyfile=KEY_FILE,
        #    tls_version=ssl.PROTOCOL_TLSv1_2
        #)
        client.on_connect = on_connect
        client.on_disconnect = on_disconnect
        client.on_publish = on_publish

        client.connect(HOST, PORT)
        client.loop_start()
        logger.info("MQTT Init Done!!")
        
        # for config #
        config = Config_model()
        os.makedirs(config.output_dir, exist_ok=True)

        # Initialize models and device
        device = select_device(device)
        yolo_model = YOLO(weights)
        yolo_model.to(device)
        
        while True:
            cam_path = cam_load()
            if cam_path != False:
                cap = cv2.VideoCapture(cam_path)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280) # 640
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1024) # 480
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.read()
                time.sleep(2)
                logger.info(f"cap.isOpened: {cap.isOpened()}")
                break
            else:
                logger.error(f'Failed to init Cam')
                time.sleep(2)
                continue

        # Get video properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # for distance #
        # Center point and pixel per meter for distance calculation
        infos = {'frame_width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'frame_height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'center_point': (frame_width//2, frame_height),
                'pixel_per_meter': 298,#130
                'txt_color':(0, 0, 0),
                'txt_background':(255, 255, 255),
                'bbox_clr' :(255, 0, 255)}


        while cap.isOpened():
            start_all = time.time()
            success, frame = cap.read()
            if not success:
                break
            annotator = Annotator(frame, line_width=3, font_size=15, pil=False)
            
            # Track only person class
            results = yolo_model.track(frame, persist=True, classes=[0])  
            #if results[0].boxes.id is not None:
                #cv2.imwrite(f"./{config.output_dir}/origin_img.jpg", frame)

            dist_result = distance_person(frame, annotator, results[0], infos, config)      

            # 거리 안에 들어오면 행동감지 + 남녀노소 실행, 1.8 -> 2.3
            if dist_result is not None and any(x < 2.3 for x in dist_result):
                # 가장 가까운 index 찾기
                min_dist_index = dist_result.index(min(dist_result))
                logger.info('[*] Start action recog!')
            
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.cpu().numpy()

                # 해당 인덱스의 데이터 추출
                box = boxes[min_dist_index]
                track_id = track_ids[min_dist_index]
                annotator_action = Annotator(frame, line_width=2, font_size=15, pil=False)

                # test(x1, y1, x2, y2)
                x1, y1, x2, y2 = map(int, box)
                inference_roi = frame[y1:y2, x1:x2]
                inference_roi_PIL = Image.fromarray(inference_roi)

                ######### 남녀노소 구분 ############
                now_datetime = datetime.datetime.now()
                bname = now_datetime.strftime("%Y%m%d-%H%M%S")
                prompt = (
                    "Your role is to determine the age and gender of the person in the photo. Just answer in the format of 'age,gender'." 
                    "When inferring the age, consider that East Asians often appear younger than their actual age and return the age as an integer."
                    "For gender, respond with one of two types: 'female' or 'male'.")
                messages = [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": prompt}]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": inference_roi_PIL},
                        ]
                    }
                ]
                start = time.time()
                output = pipe(text=messages, max_new_tokens=10)
                logger.info(f"age/gender inference time: {time.time() - start}")
                result_age_gender = output[0]["generated_text"][-1]["content"]
                logger.info(f"age/gender result: {result_age_gender}")

                # 서양인 이미지 위주로 학습되었기 때문에, 한국인 나이 추론 시 보정 필요.
                ages = int(result_age_gender.split(",")[0]) + 4
                gender_fin = result_age_gender.split(",")[1]

                # age 기준: 소아: 9세 이하, 성인: 10세 이상
                if ages < 10:
                    ages_fin = 'child'
                else:
                    ages_fin = 'adult'

                ###########  action 감지  ##########
                prompt_action = (
                    "You are an expert in human gesture recognition. "
                    "Your task is to determine whether the person in the image is clearly performing a greeting gesture. "
                    "Only consider the following case as a greeting: "
                    "1) waving one or both hands **above shoulder level**, with **the palm** visible. "
                    "Pay special attention to the position, angle, and visibility of the arms and hands"
                    "Exclude similar-looking actions such as stretching, placing hands on the waist or face, scratching the head, using a phone, resting the chin on a hand, holding and looking at a smartphone with both hands, or any casual or self-directed gestures. "
                    "If and only if the defined greeting action is clearly visible, respond with 'yes'. Otherwise, respond with 'no'. "
                    "Do not guess or infer intent. Be strict and accurate."
                )
                messages = [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": prompt_action}]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": inference_roi_PIL},
                        ]
                    }
                ]
                start_inference_time = time.time()
                output = pipe(text=messages, max_new_tokens=10)
                end_inference_time = time.time()
                inference_time = end_inference_time - start_inference_time
                result_action = output[0]["generated_text"][-1]["content"]
                logger.info(f"Greeting action inference time, pred: {inference_time:.4f}s, {result_action}")
                
                # 가장 가까운 사람의 위치 계산
                center_x = (box[0] + box[2])//2
                _, frame_w, _ = frame.shape
                loc_line_L = frame_w // 3
                loc_line_R = (frame_w // 3)*2

                if center_x < loc_line_L:
                    hello_location = "L"
                elif loc_line_L <= center_x <= loc_line_R:
                    hello_location = "C"
                else:
                    hello_location = "R"
                
                result_motion = False
                if result_action.lower() == "yes":
                    color = (0, 0, 255)
                    result_motion = True
                    # save image
                    yes_datetime = datetime.datetime.now()
                    yes_name = yes_datetime.strftime("%Y%m%d-%H%M%S")
                    label_text = f"{result_action}, {gender_fin}, {ages_fin}, {hello_location}"
                    annotator_action.box_label(box, label_text, color=color)
                    # 확인용으로 저장, 추후에는 삭제 필요
                    os.makedirs(f"./{config.output_dir}/hello_yes", exist_ok=True)
                    #cv2.imwrite(f"./{config.output_dir}/hello_yes/hello_{yes_name}_{hello_location}.jpg", frame)
                else:
                    color=(200, 20, 20)
                    result_motion = False
                    label_text = f"{result_action}, {gender_fin}, {ages_fin}, {hello_location}"
                    annotator_action.box_label(box, label_text, color=color)
                ########### 남녀노소 끝 ##############
                
                # save image
                os.makedirs(config.output_dir, exist_ok=True)
                #cv2.imwrite(f"./{config.output_dir}/out_action.jpg", frame)

                # 모든 결과를 전송하기 직전의 timestamp
                temp_now = datetime.datetime.now()
                timestamp = temp_now.strftime('%Y-%m-%d %H:%M:%S') + f'.{temp_now.microsecond:06d}'
                result_fin = {'booth_id':booth_id, 'age':ages_fin, 'gender':gender_fin, 'hello': hello_location, 'hello_check': result_motion, 'timestamp': timestamp}

                # MQTT pub #
                messageJson = json.dumps(result_fin)
                client.publish(TOPIC, messageJson, 1)
                logger.info(f"Published topic: {TOPIC}")
                logger_storage.info(messageJson)

                # When you need to reset the tracker
                yolo_model.predictor.trackers[0].reset()
                end_all = time.time()                                      
                logger.info(f"Total time: {end_all - start_all}")                 

            else:
                continue

        cap.release()

    except:
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    try:
        run()
    except:
        logger.info(traceback.format_exc())
    finally:
        cap.release()
        logger.info("camera released")
