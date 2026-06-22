import argparse
import math
import sys

import cv2
import numpy as np

last_cx = None
last_cy = None
alpha = 0.2

def buduj_maske_czerwieni(bgr: np.ndarray) -> np.ndarray:
    """Segmentacja czerwieni w HSV + czyszczenie maski (OPEN i CLOSE). Zwraca maskę 0/255."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Czerwony „zawija się” w HSV -> dwa zakresy Hue

    lower_red1 = np.array([0, 150, 80])
    upper_red1 = np.array([10, 255, 255])

    lower_red2 = np.array([170, 150, 80])
    upper_red2 = np.array([180, 255, 255])

    maska1 = cv2.inRange(hsv, lower_red1, upper_red1)
    maska2 = cv2.inRange(hsv, lower_red2, upper_red2)

    maska = cv2.bitwise_or(maska1, maska2)

    maska = cv2.GaussianBlur(maska, (9, 9), 0)

    # Morfologia: OPEN (erozja->dylatacja) usuwa kropki, CLOSE (dylatacja->erozja)
    kernel = np.ones((7, 7), np.uint8)

    maska = cv2.morphologyEx(maska, cv2.MORPH_OPEN, kernel)
    maska = cv2.morphologyEx(maska, cv2.MORPH_CLOSE, kernel)

    maska = cv2.medianBlur(maska, 5)

    return maska


def obiekt_z_momentow(maska_0_255: np.ndarray, min_pole: float = 300.0):
    """
    Liczy momenty bez konturów (założenie: jest tylko jeden czerwony obiekt).
    Zwraca:
      (cx, cy), pole_px, promien_px  albo (None, None, None)
    """
    moment = cv2.moments(maska_0_255)

    pole = moment["m00"]

    if pole < min_pole:
        return None, None, None

    cx = int(moment["m10"] / pole)
    cy = int(moment["m01"] / pole)

    kontury, _ = cv2.findContours(maska_0_255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(kontury) == 0:
        return (cx, cy), pole, 1

    (x, y), promien = cv2.minEnclosingCircle(max(kontury, key=cv2.contourArea))

    promien = int(promien)

    return (cx, cy), pole, promien


def rysuj_paski_odchylenia(img: np.ndarray, cx: int, szerokosc: int, y: int = 90,
                           wysokosc_paska: int = 16, margines: int = 10):
    """
    Rysuje paski (bars) pokazujące odchylenie lewo/prawo od środka kadru.
    - belka odniesienia: pełna szerokość (w ramce)
    - środek: pionowa kreska
    - wypełnienie: od środka do położenia obiektu (lewo/prawo)
    """
    x_srodek = szerokosc // 2

    lewy = margines
    prawy = szerokosc - margines

    cv2.rectangle(img, (lewy, y), (prawy, y + wysokosc_paska), (255, 255, 255), 1)

    cv2.line(img, (x_srodek, y), (x_srodek, y + wysokosc_paska), (255, 255, 255), 1)

    if cx < x_srodek:
        cv2.rectangle(img, (cx, y), (x_srodek, y + wysokosc_paska), (255, 0, 0), -1)
    else:
        cv2.rectangle(img, (x_srodek, y), (cx, y + wysokosc_paska), (0, 0, 255), -1)


def main() -> int:

    global last_cx, last_cy

    parser = argparse.ArgumentParser(description="LAB1: Detekcja czerwonego obiektu (momenty + bars)")
    parser.add_argument("--video", required=True, help="Ścieżka do pliku wideo, np. sample.mp4")
    parser.add_argument("--min-pole", type=float, default=300.0, help="Minimalne pole obiektu [px^2]")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"BŁĄD: Nie można otworzyć pliku wideo: {args.video}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    opoznienie_ms = int(1000 / fps) if fps and fps > 1e-3 else 20

    while True:
        ok, klatka = cap.read()
        if not ok:
            break

        h, w = klatka.shape[:2]
        x_srodek = w // 2

        maska = buduj_maske_czerwieni(klatka)

        centrum, pole, promien = obiekt_z_momentow(maska, min_pole=args.min_pole)

        # Okno 2: przetworzone i progowane (maska)
        cv2.imshow("Obraz przetworzony (maska po HSV + morfologia)", maska)

        # Okno 1: oryginał + oznaczenia
        wiz = klatka.copy()

        # Linia środka kadru (pomocniczo)
        cv2.line(wiz, (x_srodek, 0), (x_srodek, h), (255, 255, 255), 1)

        if centrum is not None:
            cx, cy = centrum

            if last_cx is None:
                last_cx = cx
                last_cy = cy

            cx = int(alpha * cx + (1 - alpha) * last_cx)
            cy = int(alpha * cy + (1 - alpha) * last_cy)

            if abs(cx - last_cx) < 2:
                cx = last_cx

            last_cx = cx
            last_cy = cy

            odchylenie = cx - x_srodek

            # Okrąg obejmujący obiekt (minimalne koło otaczające)
            cv2.circle(wiz, (cx, cy), max(promien, 1), (0, 0, 255), 2)
            cv2.circle(wiz, (cx, cy), 3, (0, 0, 255), -1)

            # Paski odchylenia (bars)
            rysuj_paski_odchylenia(wiz, cx=cx, szerokosc=w, y=40, wysokosc_paska=16)

        cv2.imshow("Obraz oryginalny (sledzenie + odchylenie)", wiz)

        klawisz = cv2.waitKey(opoznienie_ms) & 0xFF
        if klawisz in (ord("q"), 27): # q lub ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())