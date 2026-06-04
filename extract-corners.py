"""
Пример запуска:

python extract-corners.py ./camera_images \
    --board-size 8 6 \
    --output corners_selected_50.hdf5 \
    --max-images 50 \
    --coverage-grid 12 8
"""

import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_chessboard_points(
    image_path: Path,
    board_size: tuple[int, int],
    refine: bool = True,
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """
    Ищет внутренние углы шахматной доски на изображении.

    Returns
    -------
    result:
        Кортеж (corners, image_size), где:
        corners — массив формы (N, 2),
        image_size — размер изображения в формате (height, width).

        Если доска не найдена, возвращает None.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        print(f"[WARN] Не удалось прочитать изображение: {image_path}")
        return None

    height, width = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )

    found, corners = cv2.findChessboardCorners(
        gray,
        board_size,
        flags,
    )

    if not found:
        return None

    if refine:
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            1e-3,
        )

        corners = cv2.cornerSubPix(
            gray,
            corners,
            winSize=(11, 11),
            zeroZone=(-1, -1),
            criteria=criteria,
        )

    return corners.reshape(-1, 2).astype(np.float32), (height, width)


def collect_chessboard_points(
    folder: Path,
    board_size: tuple[int, int],
    recursive: bool = False,
) -> tuple[np.ndarray, list[str], tuple[int, int]]:
    """
    Обходит папку с изображениями и извлекает точки шахматной доски.

    Returns
    -------
    image_points:
        Массив формы (M, N, 2), где:
        M — количество изображений, на которых доска найдена,
        N — количество внутренних углов.
    mapping:
        Список имен изображений.
    image_size:
        Единый размер изображений в формате (height, width).
    """
    pattern = "**/*" if recursive else "*"

    image_paths = sorted(
        (
            p
            for p in folder.glob(pattern)
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: int(p.stem),
    )

    all_points = []
    image_names = []
    image_size: tuple[int, int] | None = None

    for image_path in image_paths:
        result = find_chessboard_points(image_path, board_size)

        if result is None:
            print(f"[MISS] Доска не найдена: {image_path}")
            continue

        corners, current_image_size = result

        if image_size is None:
            image_size = current_image_size
        elif current_image_size != image_size:
            raise ValueError(
                "Размеры изображений отличаются: "
                f"{image_path} имеет размер {current_image_size}, "
                f"ожидался {image_size}"
            )

        all_points.append(corners)
        image_names.append(image_path.name)

        print(f"[OK] {image_path}")

    if not all_points:
        raise RuntimeError("Не найдено ни одной шахматной доски.")

    image_points = np.stack(all_points, axis=0)

    assert image_size is not None

    return image_points, image_names, image_size


def save_hdf5_points(
    output_path: Path,
    image_points: np.ndarray,
    image_names: list[str],
    board_size: tuple[int, int],
    image_size: tuple[int, int],
) -> None:
    """
    Сохраняет точки, имена изображений и общий размер изображений в HDF5-файл.

    image_names[i] соответствует image_points[i].
    image_size хранится как атрибут в формате (height, width).
    """

    height, width = image_size
    cols, rows = board_size

    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(output_path, "w") as f:
        f.create_dataset(
            "image_points",
            data=image_points.astype(np.float32),
            compression="gzip",
            compression_opts=4,
        )

        f.create_dataset(
            "image_names",
            data=np.array(image_names, dtype=object),
            dtype=string_dtype,
            compression="gzip",
            compression_opts=4,
        )

        f.attrs["board_size"] = np.array(board_size, dtype=np.int32)

        f.attrs["cols"] = np.int32(cols)
        f.attrs["rows"] = np.int32(rows)

        f.attrs["height"] = np.int32(height)
        f.attrs["width"] = np.int32(width)


def chessboard_descriptor(
    corners: np.ndarray, image_size: tuple[int, int]
) -> np.ndarray:
    """
    Строит простой дескриптор положения шахматки на изображении.
    """
    height, width = image_size

    xs = corners[:, 0]
    ys = corners[:, 1]

    min_x, max_x = xs.min(), xs.max()
    min_y, max_y = ys.min(), ys.max()

    center_x = xs.mean() / width
    center_y = ys.mean() / height

    board_w = (max_x - min_x) / width
    board_h = (max_y - min_y) / height

    area = board_w * board_h

    return np.array(
        [center_x, center_y, board_w, board_h, area],
        dtype=np.float32,
    )


def select_images_by_coverage_and_diversity(
    image_points: np.ndarray,
    image_names: list[str],
    image_size: tuple[int, int],
    max_images: int,
    grid_size: tuple[int, int] = (12, 8),
) -> tuple[np.ndarray, list[str]]:
    """
    Отбирает изображения по двум критериям:
    1. максимальное покрытие изображения углами шахматки;
    2. разнообразие положений/масштабов шахматки.
    """
    height, width = image_size
    grid_cols, grid_rows = grid_size

    num_images = image_points.shape[0]
    max_images = min(max_images, num_images)

    num_cells = grid_cols * grid_rows
    coverage_masks = np.zeros((num_images, num_cells), dtype=bool)

    descriptors = []

    for i, corners in enumerate(image_points):
        xs = corners[:, 0]
        ys = corners[:, 1]

        cell_x = np.floor(xs / width * grid_cols).astype(int)
        cell_y = np.floor(ys / height * grid_rows).astype(int)

        cell_x = np.clip(cell_x, 0, grid_cols - 1)
        cell_y = np.clip(cell_y, 0, grid_rows - 1)

        cell_ids = cell_y * grid_cols + cell_x
        coverage_masks[i, cell_ids] = True

        descriptors.append(chessboard_descriptor(corners, image_size))

    descriptors = np.stack(descriptors, axis=0)

    selected_indices: list[int] = []
    selected_mask = np.zeros(num_images, dtype=bool)
    global_coverage = np.zeros(num_cells, dtype=bool)

    while len(selected_indices) < max_images:
        best_idx = None
        best_score = -np.inf

        for i in range(num_images):
            if selected_mask[i]:
                continue

            new_cells = coverage_masks[i] & ~global_coverage
            coverage_gain = float(new_cells.sum())

            if selected_indices:
                selected_descriptors = descriptors[selected_indices]
                distances = np.linalg.norm(
                    selected_descriptors - descriptors[i][None, :],
                    axis=1,
                )
                diversity_gain = float(distances.min())
            else:
                diversity_gain = 0.0

            # Основной критерий — новое покрытие.
            # Вторичный критерий — отличие от уже выбранных кадров.
            score = coverage_gain + 0.25 * diversity_gain

            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx is None:
            break

        selected_indices.append(best_idx)
        selected_mask[best_idx] = True
        global_coverage |= coverage_masks[best_idx]

    selected_indices = sorted(selected_indices)
    selected_points = image_points[selected_indices]
    selected_names = [image_names[i] for i in selected_indices]

    return selected_points, selected_names


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Извлечение углов шахматной доски для калибровки камеры."
    )

    parser.add_argument(
        "folder",
        type=Path,
        help="Путь к папке с изображениями.",
    )

    parser.add_argument(
        "--board-size",
        type=int,
        nargs=2,
        required=True,
        metavar=("COLS", "ROWS"),
        help="Количество внутренних углов шахматной доски: COLS ROWS. Например: 9 6.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("chessboard_points.h5"),
        help="Путь для сохранения .h5-файла.",
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Искать изображения рекурсивно во вложенных папках.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Максимальное количество изображений для отбора по покрытию.",
    )

    parser.add_argument(
        "--coverage-grid",
        type=int,
        nargs=2,
        default=(12, 8),
        metavar=("GRID_COLS", "GRID_ROWS"),
        help="Размер сетки для оценки покрытия изображения.",
    )

    args = parser.parse_args()

    folder = args.folder
    board_size = tuple(args.board_size)

    if not folder.exists():
        raise FileNotFoundError(f"Папка не найдена: {folder}")

    image_points, image_names, image_size = collect_chessboard_points(
        folder=folder,
        board_size=board_size,
        recursive=args.recursive,
    )

    if args.max_images is not None:
        image_points, image_names = select_images_by_coverage_and_diversity(
            image_points=image_points,
            image_names=image_names,
            image_size=image_size,
            max_images=args.max_images,
            grid_size=tuple(args.coverage_grid),
        )

        print()
        print(f"Отобрано изображений: {len(image_names)}")
        print("Выбранные изображения:")
        for name in image_names:
            print(f"  {name}")

    save_hdf5_points(
        output_path=args.output,
        image_points=image_points,
        image_names=image_names,
        board_size=board_size,
        image_size=image_size,
    )

    print()
    print(f"Сохранено изображений с найденной доской: {len(image_names)}")
    print(f"Файл сохранён: {args.output}")


if __name__ == "__main__":
    main()
