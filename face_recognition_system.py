import os, glob, cv2
from typing import Tuple, Optional

try:
    import face_recognition
    _HAS_FR = True
except Exception:
    _HAS_FR = False

import mediapipe as mp
mp_face = mp.solutions.face_detection

class FaceDB:
    def __init__(self, base_dir="static/face_database"):
        self.base_dir = base_dir
        self.encodings = []     
        if _HAS_FR:
            for person in os.listdir(base_dir):
                pdir = os.path.join(base_dir, person)
                if not os.path.isdir(pdir): continue
                for ip in glob.glob(os.path.join(pdir, "*.*")):
                    try:
                        img = face_recognition.load_image_file(ip)
                        locs = face_recognition.face_locations(img)
                        if not locs: continue
                        encs = face_recognition.face_encodings(img, known_face_locations=locs)
                        if encs: self.encodings.append((encs[0], person))
                    except Exception: pass
        self.detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)

    def _face_present(self, img_path:str)->bool:
        bgr = cv2.imread(img_path)
        if bgr is None: return False
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.detector.process(rgb)
        return bool(res and res.detections)

    def match(self, face_image_path:str, tolerance:float=0.5)->Tuple[bool, Optional[str]]:
        if _HAS_FR and self.encodings:
            img = face_recognition.load_image_file(face_image_path)
            locs = face_recognition.face_locations(img)
            if not locs: return False, None
            encs = face_recognition.face_encodings(img, known_face_locations=locs)
            if not encs: return False, None
            q = encs[0]
            known = [e for e,_ in self.encodings]
            matches = face_recognition.compare_faces(known, q, tolerance=tolerance)
            if any(matches):
                person = self.encodings[matches.index(True)][1]
                return True, person
            return False, None
        
        return (False, None) if not self._face_present(face_image_path) else (False, None)
