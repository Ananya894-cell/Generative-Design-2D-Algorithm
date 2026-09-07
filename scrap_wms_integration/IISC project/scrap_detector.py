import cv2
import numpy as np
import string
from perspective_correction import correct_perspective


# ==========================================
# SHAPE CLASSIFICATION
# ==========================================
def classify_shape(cnt, approx):

    vertices = len(approx)

    x, y, w, h = cv2.boundingRect(approx)
    ratio = max(w, h) / float(min(w, h))

    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)

    if perimeter == 0:
        return "irregular"

    circularity = (4 * np.pi * area) / (perimeter * perimeter)

    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)

    solidity = area / hull_area if hull_area > 0 else 0

    # -------------------------
    # Triangle
    # -------------------------
    if vertices == 3:
        return "triangle"

    # -------------------------
    # Circle
    # -------------------------
    if circularity >= 0.90:
     return "circle"
    # -------------------------
    # Square
    # -------------------------
    if vertices == 4:

        if 0.90 <= ratio <= 1.10:
            return "square"

        elif ratio >= 4:
            return "bar"

        else:
            return "rectangle"


    # -------------------------
    # L Shape
    # -------------------------
    if (
        6 <= vertices <= 8
        and solidity < 0.75
    ):
        return "l-shape"

    # -------------------------
    # Zigzag
    # -------------------------
    if (
        vertices >= 8
        and solidity < 0.75
    ):
        return "zigzag"

    # -------------------------
        # Polygon
        # -------------------------
    if 5 <= vertices <= 8:
    
        if solidity > 0.90:
            return "polygon"
    # -------------------------
    # Strip
    # -------------------------
    if ratio >= 5:
        return "strip"

    return "irregular"


# ==========================================
# MEASUREMENT HELPER
# ==========================================
def measure_edges(approx, cm_per_pixel, start_index=0):

    side_lengths = {}

    max_vertices = min(
        len(approx),
        len(string.ascii_uppercase) - start_index
    )

    for i in range(max_vertices):

        p1 = approx[i][0]
        p2 = approx[(i + 1) % len(approx)][0]

        dist = np.linalg.norm(p1 - p2)

        key = (
            string.ascii_uppercase[start_index + i] +
            string.ascii_uppercase[
                start_index + ((i + 1) % max_vertices)
            ]
        )

        side_lengths[key] = round(
            float(dist * cm_per_pixel),
            2
        )

    return side_lengths

def calculate_angles(approx):

    angles = []

    pts = [p[0] for p in approx]
    n = len(pts)

    for i in range(n):

        prev = pts[(i - 1) % n]
        curr = pts[i]
        nxt = pts[(i + 1) % n]

        v1 = prev - curr
        v2 = nxt - curr

        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 == 0 or norm2 == 0:
            angles.append(0)
            continue

        cosine = np.dot(v1, v2) / (norm1 * norm2)
        cosine = np.clip(cosine, -1, 1)

        angle = np.degrees(np.arccos(cosine))
        angles.append(round(float(angle), 2))

    return angles

def regularity_score(shape_type, side_lengths, angles, solidity=0):

    if shape_type in [
        "irregular",
        "polygon",
        "z-shape",
        "l-shape",
        "t-shape",
        "u-shape",
        "v-shape"
    ]:
        return round(float(solidity), 2)

    if len(side_lengths) == 0:
        return 0.0

    side_score = (
        min(side_lengths)
        / max(side_lengths)
    )

    if shape_type in ["square", "rectangle"]:

        angle_error = np.mean(
            np.abs(
                np.array(angles) - 90
            )
        )

        angle_score = max(
            0,
            1 - angle_error / 90
        )

        return round(
            (side_score + angle_score) / 2,
            2
        )

    elif shape_type == "triangle":

        angle_sum = sum(angles)

        score = (
            1 -
            abs(angle_sum - 180) / 180
        )

        return round(max(score, 0), 2)

    return round(side_score, 2)

def verify_shape(shape_type, score):

    if shape_type in [
        "polygon",
        "irregular",
        "l-shape",
        "zigzag"
    ]:
        return False

    return score >= 0.90

# ==========================================
# REFINE VERTICES
# ==========================================
def refine_vertices(approx):

    refined = []

    pts = [p[0] for p in approx]

    n = len(pts)

    if n < 4:
        return approx

    for i in range(n):

        prev = pts[(i - 1) % n]
        curr = pts[i]
        nxt = pts[(i + 1) % n]

        v1 = prev - curr
        v2 = nxt - curr

        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 == 0 or norm2 == 0:
            continue

        v1 = v1 / norm1
        v2 = v2 / norm2

        angle = np.degrees(
            np.arccos(
                np.clip(
                    np.dot(v1, v2),
                    -1,
                    1
                )
            )
        )

        # Remove almost straight vertices
        if angle > 170:
            continue

        refined.append([[curr[0], curr[1]]])

    if len(refined) < 3:
        return approx

    return np.array(refined, dtype=np.int32)

# ==========================================
# MAIN PROCESS FUNCTION
# ==========================================
def process_scrap(image, cm_per_pixel):

    image = correct_perspective(image)
    original = image.copy()

    # LIGHT NORMALIZATION
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    )
    l = clahe.apply(l)

    normalized = cv2.merge((l, a, b))
    normalized = cv2.cvtColor(normalized, cv2.COLOR_LAB2BGR)
    normalized = cv2.medianBlur(normalized, 5)

    # HSV SEGMENTATION
    hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)

    lower_brown = np.array([5, 40, 20])
    upper_brown = np.array([35, 255, 220])

    mask = cv2.inRange(hsv, lower_brown, upper_brown)

    # CLEANING
    kernel_open = np.ones((3, 3), np.uint8)
    kernel_close = np.ones((3, 3), np.uint8)

    cleaned = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel_open
    )

    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_CLOSE,
        kernel_close
    )

    # FIND CONTOURS
    contours, hierarchy = cv2.findContours(
        cleaned,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE
    )

    shape_colors = {
        "square": (255, 0, 0),
        "rectangle": (0, 255, 0),
        "triangle": (0, 255, 255),
        "circle": (255, 165, 0),
        "polygon": (255, 0, 255),
        "frame": (150, 75, 0),
        "l-shape": (128, 0, 255),
        "strip": (50, 150, 255),
        "bar": (0, 100, 255),
        "zigzag": (255, 50, 150),
        "irregular": (80, 80, 80)
    }

    shape_counts = {}
    annotated = original.copy()
    scrap_data = []
    scrap_id = 1

    # ensure shape_type is always defined
    shape_type = None

    for idx, cnt in enumerate(contours):

        if hierarchy is not None and hierarchy[0][idx][3] != -1:
            continue

        area = cv2.contourArea(cnt)

        if area < 500:
            continue

        # ==========================================
# ADAPTIVE CONTOUR APPROXIMATION
# ==========================================

        perimeter = cv2.arcLength(cnt, True)

        # First rough approximation
        rough = cv2.approxPolyDP(
            cnt,
            0.02 * perimeter,
            True
        )

        rough_vertices = len(rough)

        # Adaptive epsilon
        if rough_vertices <= 4:
            epsilon = 0.012 * perimeter

        elif rough_vertices <= 6:
            epsilon = 0.010 * perimeter

        elif rough_vertices <= 8:
            epsilon = 0.008 * perimeter

        elif rough_vertices <= 12:
            epsilon = 0.006 * perimeter

        else:
            epsilon = 0.004 * perimeter

        approx = cv2.approxPolyDP(
            cnt,
            epsilon,
            True
        )
        
        # FRAME DETECTION
        if hierarchy is not None and hierarchy[0][idx][2] != -1:
            shape_type = "frame"
        else:
            x, y, w, h = cv2.boundingRect(approx)
            ratio = max(w, h) / float(min(w, h))

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)

            solidity = 0
            if hull_area != 0:
                solidity = cv2.contourArea(cnt) / hull_area


            shape_type = classify_shape(cnt, approx)
            
            # Simplify regular shapes for cleaner annotations
            if shape_type in ["square", "rectangle"]:
             approx = cv2.approxPolyDP(
             cnt,
             0.02 * perimeter,
             True
         )

        # Count shapes
        if shape_type not in shape_counts:
            shape_counts[shape_type] = 1
        else:
            shape_counts[shape_type] += 1

        # Piece name
        piece_name = (
            f"{shape_type}_{shape_counts[shape_type]}"
        )

        # Color for annotation
        fill_color = shape_colors.get(
            shape_type,
            (150, 150, 150)
        )

        # DRAW FILLED SHAPE
        cv2.drawContours(
            annotated,
            [approx],
            -1,
            fill_color,
            -1
        )

        # DRAW OUTLINE
        cv2.drawContours(
            annotated,
            [approx],
            -1,
            (255, 255, 255),
            2
        )

        # OUTER VERTICES
        vertex_labels = {}
        side_lengths = {}

        for i, point in enumerate(approx):

         if i >= len(string.ascii_uppercase):
          break

         px, py = point[0]
         label = string.ascii_uppercase[i]

         vertex_labels[label] = [int(px), int(py)]

         cv2.circle(annotated, (px, py), 4, (0, 0, 0), -1)
         cv2.putText(
                annotated,
                label,
                (px + 5, py - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1
            )

        outer_measurements = measure_edges(
            approx,
            cm_per_pixel
        )
        angles = calculate_angles(approx)

        side_values = list(
            outer_measurements.values()
        )

        regularity = regularity_score(
        shape_type,
        side_values,
        angles,
        solidity
        )

        confidence = regularity

        if shape_type == "triangle":
            if ratio > 3:
                confidence *= 0.2
            if solidity < 0.90:
                confidence *= 0.5

        verified = verify_shape(
    shape_type,
    regularity
)

        flag_reason = None
        if verified:
            flag_reason = None
        elif shape_type == "triangle":
            if ratio > 3:
                flag_reason = "Very high aspect ratio for triangle"
            elif solidity < 0.90:
                flag_reason = "Low solidity for triangle"
            else:
                flag_reason = (
                    f"{shape_type} geometry inconsistent"
                )
        else:
            flag_reason = f"{shape_type} geometry inconsistent"


        inner_measurements = {}

        # FRAME INNER CONTOUR
        if shape_type == "frame":
            child_idx = hierarchy[0][idx][2]
            inner_cnt = contours[child_idx]

            inner_approx = cv2.approxPolyDP(
                inner_cnt,
                0.015 * cv2.arcLength(inner_cnt, True),
                True
            )

            cv2.drawContours(
                annotated,
                [inner_approx],
                -1,
                (255, 255, 255),
                2
            )

            for j, point in enumerate(inner_approx):
                px, py = point[0]
                label = string.ascii_uppercase[j + 4]

                vertex_labels[label] = [int(px), int(py)]

                cv2.circle(
                    annotated,
                    (px, py),
                    4,
                    (0, 0, 0),
                    -1
                )

                cv2.putText(
                    annotated,
                    label,
                    (px + 5, py - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1
                )

            inner_measurements = measure_edges(
                inner_approx,
                cm_per_pixel,
                start_index=4
            )

        # ==========================================
        # FILL RATIO & WASTE RATIO
        # ==========================================
        rect = cv2.minAreaRect(cnt)

        box_w = rect[1][0]
        box_h = rect[1][1]

        bbox_area_pixels = box_w * box_h
        if bbox_area_pixels == 0:
            bbox_area_pixels = 1

        fill_ratio = area / bbox_area_pixels
        waste_ratio = 1 - fill_ratio

        fill_ratio = round(float(fill_ratio), 2)
        waste_ratio = round(float(waste_ratio), 2)

        if fill_ratio < 0.60:
            efficiency = "low"
        elif fill_ratio < 0.80:
            efficiency = "medium"
        else:
            efficiency = "high"

        M = cv2.moments(cnt)

        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            cx, cy = 0, 0

        cv2.putText(
            annotated,
            piece_name,
            (cx - 40, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            2
        )

        scrap_info = {
            "id": scrap_id,
            "piece_name": piece_name,
            "shape_type": shape_type,
            "shape_confidence": float(confidence),
            "regularity_score": float(regularity),
            "verified_shape": bool(verified),
            "flag_reason": flag_reason,
            "centroid": {
                "x": int(cx),
                "y": int(cy)
            },
            "centroid_cm": {
                "x": round(cx * cm_per_pixel, 2),
                "y": round(cy * cm_per_pixel, 2)
            },
            "bounding_box": {
            "width_cm": round(float(box_w * cm_per_pixel), 2),
            "height_cm": round(float(box_h * cm_per_pixel), 2)
            },
            "vertices_count": len(approx),
            "vertex_labels": vertex_labels,
            "angles_deg": angles,
            "outer_side_lengths_cm": outer_measurements,
            "inner_side_lengths_cm": inner_measurements,
            "area_cm2": round(
                float(area * (cm_per_pixel ** 2)),
                2
            ),
            "perimeter_cm": round(
            float(perimeter * cm_per_pixel),
            2
            ),
            "fill_ratio": fill_ratio,
            "waste_ratio": waste_ratio,
            "material_efficiency": efficiency
        }

        scrap_data.append(scrap_info)
        scrap_id += 1

    # ==========================================
    # SPATIAL PROXIMITY
    # ==========================================
    # Initialize spatial relationships list and nearby lists
    spatial_relationships = []

    for scrap in scrap_data:
        scrap["nearby_scraps"] = []

    for i in range(len(scrap_data)):

        c1 = np.array([
            scrap_data[i]["centroid"]["x"],
            scrap_data[i]["centroid"]["y"]
        ])

        for j in range(i + 1, len(scrap_data)):

            c2 = np.array([
                scrap_data[j]["centroid"]["x"],
                scrap_data[j]["centroid"]["y"]
            ])

            distance_pixels = np.linalg.norm(c1 - c2)

            distance_cm = round(
                float(distance_pixels * cm_per_pixel),
                2
            )

            relationship = "nearby"

            if distance_cm <= 5:
                relationship = "adjacent"

            scrap_data[i]["nearby_scraps"].append(
                {
                    "piece": scrap_data[j]["piece_name"],
                    "distance_cm": distance_cm,
                    "relationship": relationship
                }
            )

            scrap_data[j]["nearby_scraps"].append(
                {
                    "piece": scrap_data[i]["piece_name"],
                    "distance_cm": distance_cm,
                    "relationship": relationship
                }
            )

            spatial_relationships.append({
                "source": scrap_data[i]["piece_name"],
                "target": scrap_data[j]["piece_name"],
                "distance_cm": distance_cm,
                "relationship": relationship
            })

    return annotated, scrap_data, spatial_relationships, original