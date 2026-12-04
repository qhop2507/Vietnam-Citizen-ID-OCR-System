import cv2
import numpy as np

from app.config import CARD_HEIGHT, CARD_WIDTH


class PerspectiveTransform:
    """
    Thực hiện Perspective Transform từ polygon YOLO Segmentation,
    chuẩn hóa kích thước thẻ CCCD và tự xoay về chiều đúng.
    """

    @staticmethod
    def order_points(pts: np.ndarray) -> np.ndarray:
        """
        Sắp xếp 4 điểm theo thứ tự: top-left, top-right, bottom-right, bottom-left.
        """
        return PerspectiveTransform.order_points_landscape(pts, align_landscape=False)

    @staticmethod
    def order_points_landscape(
        pts: np.ndarray,
        align_landscape: bool = True,
    ) -> np.ndarray:
        """
        Sắp xếp 4 điểm theo chiều kim đồng hồ trong tọa độ ảnh (y hướng xuống).
        Nếu thẻ đang xoay dọc 90 độ (chiều cao > chiều rộng), xoay vòng 1 bước
        để cạnh dài luôn nằm ngang mà không làm lật gương ảnh.
        """
        pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
        cx, cy = pts.mean(axis=0)
        angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
        pts = pts[np.argsort(angles)]

        # Chọn điểm bắt đầu gần góc trên-trái nhất
        start = int(np.argmin(pts[:, 0] + pts[:, 1]))
        pts = np.roll(pts, -start, axis=0)

        # Đảm bảo thứ tự chiều kim đồng hồ (trong hệ tọa độ ảnh y hướng xuống, cross > 0)
        p0, p1, p2, p3 = pts
        cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if cross < 0:
            pts = np.array([p0, p3, p2, p1], dtype=np.float32)

        if align_landscape:
            tl, tr, br, bl = pts
            w_avg = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl))
            h_avg = 0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))
            if h_avg > w_avg * 1.05:
                pts = np.array([tr, br, bl, tl], dtype=np.float32)

        return pts.astype(np.float32)

    @staticmethod
    def _intersect_lines(line1, line2):
        """Tìm giao điểm hai đường thẳng dạng (vx, vy, x0, y0) từ cv2.fitLine."""
        vx1, vy1, x1, y1 = [float(v) for v in np.asarray(line1).ravel()]
        vx2, vy2, x2, y2 = [float(v) for v in np.asarray(line2).ravel()]
        denom = vx1 * vy2 - vy1 * vx2
        if abs(denom) < 1e-6:
            return None
        t = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / denom
        return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)

    @staticmethod
    def extract_corners(polygon: np.ndarray) -> np.ndarray:
        """
        Trích xuất 4 góc thật của thẻ từ polygon segmentation để nắn phẳng méo phối cảnh.
        """
        polygon = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        hull = cv2.convexHull(polygon).reshape(-1, 2)
        hull_area = max(float(cv2.contourArea(hull)), 1.0)
        peri = cv2.arcLength(hull, True)

        for eps in np.linspace(0.01, 0.08, 36):
            ap = cv2.approxPolyDP(hull, float(eps) * peri, True)
            if len(ap) == 4 and cv2.isContourConvex(ap):
                if float(cv2.contourArea(ap)) >= 0.90 * hull_area:
                    return ap.reshape(4, 2).astype(np.float32)

        # Fallback: fit 4 cạnh từ convex hull dựa trên hướng của minAreaRect
        rect = cv2.minAreaRect(hull)
        box = PerspectiveTransform.order_points_landscape(cv2.boxPoints(rect), align_landscape=False)
        max_dim = max(float(rect[1][0]), float(rect[1][1]), 1.0)

        edges = [(box[i], box[(i + 1) % 4]) for i in range(4)]
        edge_pts = [[] for _ in range(4)]

        for pt in hull:
            best_edge = -1
            best_dist = float("inf")
            for idx, (a, b) in enumerate(edges):
                ab = b - a
                ab_len2 = float(np.dot(ab, ab))
                if ab_len2 < 1e-6:
                    continue
                proj = float(np.dot(pt - a, ab) / ab_len2)
                if proj < 0.15 or proj > 0.85:
                    continue
                perp = abs(float(ab[0] * (pt[1] - a[1]) - ab[1] * (pt[0] - a[0]))) / np.sqrt(ab_len2)
                if perp < best_dist:
                    best_dist = perp
                    best_edge = idx
            if best_edge >= 0 and best_dist <= 0.12 * max_dim:
                edge_pts[best_edge].append(pt)

        if all(len(pts_list) >= 2 for pts_list in edge_pts):
            lines = [
                cv2.fitLine(np.array(pts_list, dtype=np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
                for pts_list in edge_pts
            ]
            corners = []
            for i in range(4):
                inter = PerspectiveTransform._intersect_lines(lines[(i - 1) % 4], lines[i])
                if inter is None or np.linalg.norm(inter - box[i]) > 0.20 * max_dim:
                    corners = []
                    break
                corners.append(inter)
            if len(corners) == 4:
                return np.array(corners, dtype=np.float32)

        return box.astype(np.float32)

    @staticmethod
    def expand_quad(
        rect: np.ndarray,
        top: float = 0.015,
        bottom: float = 0.030,
        left: float = 0.015,
        right: float = 0.015,
    ) -> np.ndarray:
        """
        Mở rộng 4 đỉnh tứ giác ra ngoài theo các cạnh để không cắt lẹm dòng sát mép thẻ.
        """
        tl, tr, br, bl = rect.astype(np.float32)

        top_vec = tr - tl
        bot_vec = br - bl
        left_vec = bl - tl
        right_vec = br - tr

        new_tl = tl - left * top_vec - top * left_vec
        new_tr = tr + right * top_vec - top * right_vec
        new_br = br + right * bot_vec + bottom * right_vec
        new_bl = bl - left * bot_vec + bottom * left_vec

        return np.array([new_tl, new_tr, new_br, new_bl], dtype=np.float32)

    @staticmethod
    def estimate_source_width(polygon: np.ndarray) -> float:
        """Ước lượng chiều dài cạnh lớn của thẻ trên ảnh gốc."""
        polygon = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if len(polygon) < 3:
            return 0.0
        rect = cv2.minAreaRect(polygon)
        return float(max(rect[1][0], rect[1][1]))

    @staticmethod
    def ensure_upright(card: np.ndarray) -> np.ndarray:
        """
        Kiểm tra nhanh thẻ có bị lộn ngược 180 độ không dựa trên mật độ màu Quốc huy
        (góc trên-trái) so với góc dưới-phải.
        """
        if card is None or card.size == 0:
            return card
        h, w = card.shape[:2]
        hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
        warm_mask = (
            ((hsv[:, :, 0] <= 28) | (hsv[:, :, 0] >= 160))
            & (hsv[:, :, 1] > 55)
            & (hsv[:, :, 2] > 40)
        )
        tl = float(warm_mask[int(0.03 * h) : int(0.40 * h), int(0.03 * w) : int(0.28 * w)].mean())
        br = float(warm_mask[int(0.60 * h) : int(0.97 * h), int(0.72 * w) : int(0.97 * w)].mean())
        if br > tl + 0.02:
            return cv2.rotate(card, cv2.ROTATE_180)
        return card

    @staticmethod
    def four_point_transform(
        image: np.ndarray,
        pts: np.ndarray,
        target_size=(CARD_WIDTH, CARD_HEIGHT),
        src_width: float = 0.0,
    ) -> np.ndarray:
        """
        Perspective Transform từ 4 điểm về kích thước chuẩn hóa.
        """
        rect = PerspectiveTransform.order_points_landscape(pts, align_landscape=True)
        out_w, out_h = int(target_size[0]), int(target_size[1])

        dst = np.array(
            [
                [0, 0],
                [out_w - 1, 0],
                [out_w - 1, out_h - 1],
                [0, out_h - 1],
            ],
            dtype=np.float32,
        )

        matrix = cv2.getPerspectiveTransform(rect, dst)
        interp = cv2.INTER_LANCZOS4 if (0 < src_width < 800) else cv2.INTER_CUBIC

        warped = cv2.warpPerspective(
            image,
            matrix,
            (out_w, out_h),
            flags=interp,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return warped

    @staticmethod
    def transform(
        image: np.ndarray,
        polygon: np.ndarray,
        extra_bottom: float = 0.0,
    ) -> np.ndarray:
        """
        Perspective Transform từ polygon YOLO Segmentation.
        """
        if image is None:
            raise ValueError("Input image is None.")
        if polygon is None:
            raise ValueError("Polygon is None.")

        polygon = np.asarray(polygon, dtype=np.float32)
        if len(polygon) < 4:
            raise ValueError("Polygon must contain at least 4 points.")

        src_width = PerspectiveTransform.estimate_source_width(polygon)
        corners = PerspectiveTransform.extract_corners(polygon)
        ordered = PerspectiveTransform.order_points_landscape(corners, align_landscape=True)
        expanded = PerspectiveTransform.expand_quad(
            ordered,
            top=0.015,
            bottom=0.030 + float(extra_bottom),
            left=0.015,
            right=0.015,
        )
        card = PerspectiveTransform.four_point_transform(
            image,
            expanded,
            target_size=(CARD_WIDTH, CARD_HEIGHT),
            src_width=src_width,
        )
        return PerspectiveTransform.ensure_upright(card)
