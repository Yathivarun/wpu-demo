import os
import glob
import time
import threading
from queue import Queue
import requests
from flask import Flask, request, Response
import pygame
import io
import base64

# Configuration
IMAGE_DIR = './scenes'   # directory containing scene images named by scene_id
SLIDESHOW_INTERVAL = 30          # seconds per scene
SWAPPED_DISPLAY_TIME = 20        # seconds to show swapped/error image
REMOTE_SERVER_URL = 'http://server_3090.local:5000/face-swap'  # replace with actual server URL
ERROR_IMAGE_PATH = '/home/pi/error.png'  # local error image path
TIMEOUT_MESSAGE = 'Request timed out due to high latency'

# State definitions
state_lock = threading.Lock()
state = 'SLIDESHOW'

# Shared info
current_scene_id = None
next_scene_id = None
face_image_bytes = None
swap_results = Queue()

# Flask app
app = Flask(__name__)

@app.route('/api/face', methods=['POST'])
def receive_face():
    global state, face_image_bytes
    # accept raw JPEG body
    face_image_bytes = request.data
    if not face_image_bytes:
        return Response('No image data', status=400)
    
    # Save the received face image
    face_image_path = 'face.jpg'
    with open(face_image_path, 'wb') as f:
        f.write(face_image_bytes)

    with state_lock:
        state = 'PROCESSING'

    # start background swap
    threading.Thread(target=process_swap, daemon=True).start()
    return Response('processing', status=202)

@app.route('/api/state', methods=['GET'])
def get_state():
    with state_lock:
        # return plain text state for C++ client
        return Response(state, mimetype='text/plain')

def process_swap():
    global state
    start_time = time.time()
    try:
        # prepare multipart for remote server
        files = {
            'face': ('face.jpg', face_image_bytes, 'image/jpeg'),
            'current_scene_id': (None, str(current_scene_id)),
            'next_scene_id': (None, str(next_scene_id))
        }
        resp = requests.post(REMOTE_SERVER_URL, files=files, timeout=SLIDESHOW_INTERVAL)
        resp.raise_for_status()
        data = resp.json()
        
        if not data["current_face_swapped_scene"].strip():
            img1 = None
        else:
            img1 = base64.b64decode(data["current_face_swapped_scene"])
            
        if not data["next_face_swapped_scene"].strip():
            img2 = None
        else:
            img2 = base64.b64decode(data["next_face_swapped_scene"])
        swap_results.put(('success', img1, img2, start_time))
    except requests.exceptions.Timeout:
        swap_results.put(('timeout', None, None, start_time))
    except Exception as e:
        print(f"Error during face swap: {e}")
        swap_results.put(('error', str(e), None, start_time))


def slideshow_loop():
    global state, current_scene_id, next_scene_id
    pygame.init()
    screen = pygame.display.set_mode((0,0), pygame.FULLSCREEN)
    clock = pygame.time.Clock()

    # load scenes
    files = sorted(glob.glob(os.path.join(IMAGE_DIR, '*')))
    scene_ids = [os.path.basename(f).strip('.jpg') for f in files]
    images = [pygame.image.load(f).convert() for f in files]
    
    # Resize images to resolution 800 x 480
    images = [pygame.transform.scale(img, (1920, 1080)) for img in images]

    idx = 0
    last_switch = time.time()

    while True:
        now = time.time()
        # check for swap results
        if not swap_results.empty():
            result = swap_results.get()
            handle_swap_result(screen, result)

        with state_lock:
            current_state = state

        if current_state in ['SLIDESHOW', 'PROCESSING']:
            if now - last_switch >= SLIDESHOW_INTERVAL:
                last_switch = now
                idx = (idx + 1) % len(images)
            screen.blit(images[idx], (0, 0))
            pygame.display.flip()
            current_scene_id = scene_ids[idx]
            next_scene_id = scene_ids[(idx + 1) % len(images)]

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
        clock.tick(30)


def handle_swap_result(screen, result):
    global state
    kind = result[0]
    with state_lock:
        state = 'SWAPPED'

    if kind == 'success':
        _, img1, img2, start_time = result
        elapsed = time.time() - start_time
        
        if elapsed < SLIDESHOW_INTERVAL:
            if img1 is None:
                return
            img_bytes = img1
        else:
            if img2 is None:
                return
            img_bytes = img2
        
        # img_bytes = img1 if elapsed < SLIDESHOW_INTERVAL else img2
        show_temp_image(screen, img_bytes)
    elif kind == 'timeout':
        show_temp_image(screen, open(ERROR_IMAGE_PATH, 'rb').read())
    else:
        show_error_text(screen, result[1] or 'Unknown error')

    with state_lock:
        state = 'SLIDESHOW'


def show_temp_image(screen, img_bytes):
    # load from bytes
    buf = io.BytesIO(img_bytes)
    tmp_surface = pygame.image.load(buf).convert()
    tmp_surface = pygame.transform.scale(tmp_surface, (1920, 1080))
    screen.blit(tmp_surface, (0,0))
    pygame.display.flip()
    time.sleep(SWAPPED_DISPLAY_TIME)


def show_error_text(screen, message):
    font = pygame.font.SysFont('Arial', 40)
    text_surf = font.render(message, True, (255, 0, 0))
    screen.fill((0,0,0))
    rect = text_surf.get_rect(center=screen.get_rect().center)
    screen.blit(text_surf, rect)
    pygame.display.flip()
    time.sleep(SWAPPED_DISPLAY_TIME)

if __name__ == '__main__':
    threading.Thread(target=slideshow_loop, daemon=True).start()
    app.run(host='0.0.0.0', port=5000)
