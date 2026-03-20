import warnings
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kurtosis
from scipy.stats import skew
from skimage.feature import hog
from skimage.feature import local_binary_pattern as lbp

stevilo_moznih_oznak = 10

ucni_vzorci: np.ndarray = np.load("učni_vzorci.npy")
ucne_oznake: np.ndarray = np.load("učne_oznake.npy")


# Oznake so med 0 in 9
stej_oznake = [0] * 10
skupaj_oznake = np.zeros((10, 28 * 28))

for i in range(len(ucni_vzorci)):
    skupaj_oznake[ucne_oznake[i]] = np.add(skupaj_oznake[ucne_oznake[i]], ucni_vzorci[i].flatten())
    stej_oznake[ucne_oznake[i]] += 1

for i in range(stevilo_moznih_oznak):
    skupaj_oznake[i] /= stej_oznake[i]

subplot: tuple[plt.Figure, plt.Axes] = plt.subplots(2, 5)
fig, axs = subplot

for i, ax in enumerate(axs.flat):
    ax.imshow(skupaj_oznake[i].reshape(28, 28), cmap="gray")
    ax.set_title(f"Oznaka {i}")
    ax.axis("off")

plt.tight_layout()
# plt.show()

# Naloga 1

# Velikost področja predmeta
velikost_oznak_my = np.zeros(10)
velikost_oznak_np = np.zeros(10)

for idx, oznaka in enumerate(skupaj_oznake):
    velikost_oznak_my[idx] = np.sum(oznaka != 0) / oznaka.size
    velikost_oznak_np[idx] = np.count_nonzero(oznaka) / oznaka.size

print("Velikost oznak my", velikost_oznak_my)
print("Velikost oznak np", velikost_oznak_np)


# Povprečna svetilnost
svetilnost_oznak_my = np.zeros(10)
svetilnost_oznak_np = np.zeros(10)
for idx, oznaka in enumerate(skupaj_oznake):
    svetilnost_oznak_my[idx] = np.sum(oznaka) / oznaka.size
    svetilnost_oznak_np[idx] = np.mean(oznaka)

print("Povprečna svetilnost my:", svetilnost_oznak_my)
print("Povprečna svetilnost np:", svetilnost_oznak_np)

# Varianca svetilnosti
varianca_oznak_my = np.zeros(10)
varianca_oznak_np = np.zeros(10)

for idx, oznaka in enumerate(skupaj_oznake):
    verjetnost_oznak = 1 / oznaka.size
    pricakovana_vrednost = np.sum(verjetnost_oznak * oznaka)
    varianca_oznak_my[idx] = np.sum(verjetnost_oznak * (oznaka - pricakovana_vrednost) ** 2)
    varianca_oznak_np[idx] = np.var(oznaka)

print("Varianca my:", varianca_oznak_my)
print("Varianca np:", varianca_oznak_np)

# Simetričnost porazdelitve
simetricnost_oznak_my = np.zeros(10)
simetricnost_oznak_sc = np.zeros(10)

for idx, oznaka in enumerate(skupaj_oznake):
    povprecna_vrednost = np.sum(oznaka) / oznaka.size
    varianca = np.sum((oznaka - povprecna_vrednost) ** 2) / oznaka.size
    standardna_diviacija = np.sqrt(varianca)

    # https://en.wikipedia.org/wiki/Skewness
    # skew = E[((X - mu) / sig)^3]
    simetricnost_oznak_my[idx] = np.sum(((oznaka - povprecna_vrednost) / standardna_diviacija) ** 3) / oznaka.size
    simetricnost_oznak_sc[idx] = skew(oznaka.flatten())

print("Simetričnost my:", simetricnost_oznak_my)
print("Simetričnost sc:", simetricnost_oznak_sc)


# Odvečna kurtoza
kurtoza_oznak_my = np.zeros(10)
kurtoza_oznak_sc = np.zeros(10)

kurtoza_oznak_my_fish = np.zeros(10)
kurtoza_oznak_sc_fish = np.zeros(10)

for idx, oznaka in enumerate(skupaj_oznake):
    povprecna_vrednost = np.sum(oznaka) / oznaka.size
    varianca = np.sum((oznaka - povprecna_vrednost) ** 2) / oznaka.size
    standardna_diviacija = np.sqrt(varianca)

    # https://en.wikipedia.org/wiki/Kurtosis
    # E[((X - mu) / sig)^4]
    kurtoza_oznak_my[idx] = np.sum(((oznaka - povprecna_vrednost) / standardna_diviacija) ** 4) / oznaka.size
    kurtoza_oznak_sc[idx] = kurtosis(oznaka, fisher=False)

    kurtoza_oznak_my_fish[idx] = np.sum(((oznaka - povprecna_vrednost) / standardna_diviacija) ** 4) / oznaka.size - 3
    kurtoza_oznak_sc_fish[idx] = kurtosis(oznaka, fisher=True)

print("Kurtosa my:", kurtoza_oznak_my)
print("Kurtosa sc:", kurtoza_oznak_sc)

print("Kurtosa fish my:", kurtoza_oznak_my_fish)
print("Kurtosa fish sc:", kurtoza_oznak_sc_fish)


# Uspešnost razvrščanja

def knn(znacilka: float, znacilke: list[float], oznake: list[int], st_sosedov: int) -> int:
    """
    Moja implementacija knn
    Args:
        - znacilka: vrednosti ki jo želimo kategorizirati
        - značilke: vrednosti ki so kategorizirae
        - oznake: kategorije
        - st_sosedov: število najbližjih sosedov
    Returns:
        - najbližja kategorija
    """
    indeksi_po_razdalji = sorted(
        range(len(znacilke)),
        key=lambda i: abs(znacilka - znacilke[i])
    )

    najblizji_indeksi = indeksi_po_razdalji[:st_sosedov]
    najblizje_oznake = [oznake[i] for i in najblizji_indeksi]

    return max(najblizje_oznake, key=najblizje_oznake.count)


def test_knn(metoda: str, st_vzorcev: int, st_sosedov: int, st_testov: int) -> float:
    """
    Args:
        - velikost
        - povprečna svetilnost
        - varianca svetilnosti
        - skewness
        - kurtosis
    """

    correct_guess = 0
    for _ in range(st_testov):
        vsi_indeksi = np.random.choice(len(ucni_vzorci), st_vzorcev + 1, replace=False)
        nakljucni_idx = vsi_indeksi[:st_vzorcev]
        en_idx = vsi_indeksi[-1]

        nakljucni_vzorci = ucni_vzorci[nakljucni_idx]
        nakljucne_oznake = ucne_oznake[nakljucni_idx]

        nakljucni_vzorec = ucni_vzorci[en_idx]
        nakljucna_oznaka = ucne_oznake[en_idx]

        znacilke = np.zeros(st_vzorcev)

        match metoda:
            case "velikost":
                for idx, vzorec in enumerate(nakljucni_vzorci):
                    znacilke[idx] = np.count_nonzero(vzorec.flatten()) / vzorec.size

                znacilka = np.count_nonzero(nakljucni_vzorec.flatten()) / nakljucni_vzorec.size
            case "povprečna svetilnost":
                for idx, vzorec in enumerate(nakljucni_vzorci):
                    znacilke[idx] = np.mean(vzorec.flatten())

                znacilka = np.mean(nakljucni_vzorec.flatten())
            case "varianca svetilnosti":
                for idx, vzorec in enumerate(nakljucni_vzorci):
                    znacilke[idx] = np.var(vzorec.flatten())

                znacilka = np.var(nakljucni_vzorec.flatten())
            case "skewness":
                for idx, vzorec in enumerate(nakljucni_vzorci):
                    znacilke[idx] = skew(vzorec.flatten())

                znacilka = skew(nakljucni_vzorec.flatten())
            case "kurtosis":
                for idx, vzorec in enumerate(nakljucni_vzorci):
                    znacilke[idx] = kurtosis(vzorec.flatten())

                znacilka = kurtosis(nakljucni_vzorec.flatten())
            case _:
                print("Možni argumenti: velikost, povprečna svetilnost, varianca svetilnosti, skewness, kurtosis")
                return 0.0

        knn_result = knn(znacilka, znacilke, nakljucne_oznake, st_sosedov)
        if knn_result == nakljucna_oznaka:
            correct_guess += 1

    uspesnost = correct_guess / st_testov * 100
    print(f"Pravilnost metode {metoda}: {uspesnost}%")
    return uspesnost


def boxplot_uspesnosti(metode: list[str], st_vzorcev: int, st_sosedov: int, st_testov: int, st_ponovitev: int):
    rezultati = []

    for metoda in metode:
        uspesnosti = []
        for _ in range(st_ponovitev):
            uspesnosti.append(test_knn(metoda, st_vzorcev, st_sosedov, st_testov))
        rezultati.append(uspesnosti)

    plt.figure(figsize=(10, 6))
    plt.boxplot(rezultati, tick_labels=metode)
    plt.ylabel("Uspešnost (%)")
    plt.title("Primerjava uspešnosti metod")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()


metode = [
    "velikost",
    "povprečna svetilnost",
    "varianca svetilnosti",
    "skewness",
    "kurtosis",
]

# boxplot_uspesnosti(metode, 100, 10, 1000, 20)

# Naloga 2
# HOG
HOG_KERNEL = [-1, 0, 1]
HOG_BIN_COUNT = 9
HOG_CELL_SIZE = 2


def my_hog(grayscale_image: np.ndarray,
           bin_count: int = HOG_BIN_COUNT,
           cell_size: int = HOG_CELL_SIZE) -> np.ndarray:

    grayscale_image = grayscale_image.astype(np.float64)
    image_height, image_width = grayscale_image.shape

    if image_height % cell_size != 0:
        raise ValueError(f"Image height ({image_height}) must be a multiple of cell size ({cell_size})")
    if image_width % cell_size != 0:
        raise ValueError(f"Image width ({image_width}) must be a multiple of cell size ({cell_size})")

    # Gradient [-1, 0, 1]
    gradient_x = np.zeros((image_height, image_width))
    gradient_y = np.zeros((image_height, image_width))
    gradient_x[1:-1, :] = grayscale_image[2:, :] - grayscale_image[:-2, :]
    gradient_y[:, 1:-1] = grayscale_image[:, 2:] - grayscale_image[:, :-2]

    amplitudes = np.sqrt(gradient_y**2 + gradient_x**2)
    angles = np.arctan2(gradient_x, gradient_y) % np.pi

    cell_count_h = int(image_height // cell_size)
    cell_count_w = int(image_width // cell_size)
    bin_width = np.pi / bin_count

    histograms = np.zeros((cell_count_h, cell_count_w, bin_count))

    for row in range(cell_count_h):
        for col in range(cell_count_w):
            row_start = row * cell_size
            row_end = row_start + cell_size
            col_start = col * cell_size
            col_end = col_start + cell_size

            cell_amplitudes = amplitudes[row_start:row_end, col_start:col_end]
            cell_angles = angles[row_start:row_end, col_start:col_end]

            bin_indices = np.floor(cell_angles / bin_width).astype(int)
            bin_indices[bin_indices == bin_count] = 0

            for bin_index in range(bin_count):
                histograms[row, col, bin_index] = cell_amplitudes[bin_indices == bin_index].sum()

    normalized_blocks = np.zeros((cell_count_h, cell_count_w, bin_count))
    eps = 1e-5

    for row in range(cell_count_h):
        for col in range(cell_count_w):
            block = histograms[row:row + 1, col:col + 1, :]
            normalized = block / np.sqrt(np.sum(block ** 2) + eps ** 2)
            normalized = np.minimum(normalized, 0.2)
            normalized = normalized / np.sqrt(np.sum(normalized ** 2) + eps ** 2)
            normalized_blocks[row, col, :] = normalized

    return normalized_blocks.ravel()


random_index = np.random.choice(len(ucni_vzorci))

fd_sk = hog(
    ucni_vzorci[random_index],
    orientations=HOG_BIN_COUNT,
    pixels_per_cell=(HOG_CELL_SIZE, HOG_CELL_SIZE),
    cells_per_block=(1, 1),
    visualize=False,
)

fd_my = my_hog(
    ucni_vzorci[random_index],
    bin_count=HOG_BIN_COUNT,
    cell_size=HOG_CELL_SIZE,
)

print("Library shape:", fd_sk.shape)
print("My shape:     ", fd_my.shape)

mse = np.mean((fd_sk - fd_my) ** 2)
correlation = np.corrcoef(fd_sk, fd_my)[0, 1]

print(f"Mean Squared Error: {mse:.12f}")
print(f"Correlation: {correlation:.12f}")

# H-LBP


type LBPMethod = Literal["default", "ror", "uniform", "nri_uniform", "var"]


def _bit_rotate_right(value: int, bit_count: int) -> int:
    """Rotate a bit pattern one step to the right."""
    return ((value >> 1) | ((value & 1) << (bit_count - 1))) & ((1 << bit_count) - 1)


def _bilinear_interpolate(image: np.ndarray, row: float, col: float) -> float:
    """Sample `image` at floating-point coordinates using bilinear interpolation."""
    image_height, image_width = image.shape

    row_floor = int(np.floor(row))
    col_floor = int(np.floor(col))
    row_ceil = row_floor + 1
    col_ceil = col_floor + 1

    row_fraction = row - row_floor
    col_fraction = col - col_floor

    def get_pixel(pixel_row: int, pixel_col: int) -> float:
        if 0 <= pixel_row < image_height and 0 <= pixel_col < image_width:
            return float(image[pixel_row, pixel_col])
        return 0.0

    top = (1 - col_fraction) * get_pixel(row_floor, col_floor) + col_fraction * get_pixel(row_floor, col_ceil)
    bottom = (1 - col_fraction) * get_pixel(row_ceil, col_floor) + col_fraction * get_pixel(row_ceil, col_ceil)
    return (1 - row_fraction) * top + row_fraction * bottom


def my_lbp(grayscale_image: np.ndarray,
           point_count: int = 8,
           radius: float = 1.0,
           method: LBPMethod = "default") -> np.ndarray:
    """
    Compute a Local Binary Pattern image for a 2D grayscale image.

    The implementation follows the same core steps as
    `skimage.feature.local_binary_pattern`:
    bilinear neighbor sampling on a circle, thresholding against the center
    pixel, and method-specific pattern encoding.

    Args:
        grayscale_image: Input 2D grayscale image.
        point_count: Number of circularly symmetric sampling points.
        radius: Sampling radius in pixels.
        method: Pattern encoding strategy.

    Returns:
        LBP-coded image with the same shape as the input.
    """
    if grayscale_image.ndim != 2:
        raise ValueError("LBP expects a 2D grayscale image")
    if point_count <= 0:
        raise ValueError("point_count must be positive")
    if radius <= 0:
        raise ValueError("radius must be positive")

    valid_methods = {"default", "ror", "uniform", "nri_uniform", "var"}
    if method not in valid_methods:
        raise ValueError(f"Unsupported LBP method: {method}")

    if np.issubdtype(grayscale_image.dtype, np.floating):
        warnings.warn(
            "Applying local_binary_pattern to floating-point images may give unexpected results.",
            stacklevel=2,
        )

    image = np.ascontiguousarray(grayscale_image, dtype=np.float64)
    image_height, image_width = image.shape

    weights = 2 ** np.arange(point_count, dtype=np.int32)
    row_offsets = np.round(
        -radius * np.sin(2 * np.pi * np.arange(point_count, dtype=np.float64) / point_count),
        5,
    )
    col_offsets = np.round(
        radius * np.cos(2 * np.pi * np.arange(point_count, dtype=np.float64) / point_count),
        5,
    )

    texture = np.zeros(point_count, dtype=np.float64)
    signed_texture = np.zeros(point_count, dtype=np.int8)
    rotation_chain = np.zeros(point_count, dtype=np.int32)
    output = np.zeros((image_height, image_width), dtype=np.float64)

    for row in range(image_height):
        for col in range(image_width):
            for i in range(point_count):
                texture[i] = _bilinear_interpolate(
                    image,
                    row + row_offsets[i],
                    col + col_offsets[i],
                )

            signed_texture[:] = (texture - image[row, col] >= 0).astype(np.int8)
            lbp_code = 0.0

            if method == "var":
                texture_sum = np.sum(texture)
                texture_var = np.sum(texture * texture)
                texture_var = (texture_var - (texture_sum * texture_sum) / point_count) / point_count
                lbp_code = texture_var if texture_var != 0 else np.nan
            elif method in {"uniform", "nri_uniform"}:
                changes = 0
                for i in range(point_count - 1):
                    changes += signed_texture[i] != signed_texture[i + 1]

                if method == "nri_uniform":
                    if changes <= 2:
                        one_count = 0
                        first_one = -1
                        first_zero = -1

                        for i in range(point_count):
                            if signed_texture[i]:
                                one_count += 1
                                if first_one == -1:
                                    first_one = i
                            elif first_zero == -1:
                                first_zero = i

                        if one_count == 0:
                            lbp_code = 0
                        elif one_count == point_count:
                            lbp_code = point_count * (point_count - 1) + 1
                        else:
                            if first_one == 0:
                                rotation_index = one_count - first_zero
                            else:
                                rotation_index = point_count - first_one
                            lbp_code = 1 + (one_count - 1) * point_count + rotation_index
                    else:
                        lbp_code = point_count * (point_count - 1) + 2
                else:
                    if changes <= 2:
                        lbp_code = float(np.sum(signed_texture))
                    else:
                        lbp_code = point_count + 1
            else:
                lbp_code = float(np.sum(signed_texture * weights))

                if method == "ror":
                    rotation_chain[0] = int(lbp_code)
                    for i in range(1, point_count):
                        rotation_chain[i] = _bit_rotate_right(rotation_chain[i - 1], point_count)
                    lbp_code = float(np.min(rotation_chain))

            output[row, col] = lbp_code

    return output


random_index = np.random.choice(len(ucni_vzorci))

lbp_output = lbp(ucni_vzorci[random_index], 1, 1, method="default")
my_lbp_output = my_lbp(
    ucni_vzorci[random_index],
    point_count=1,
    radius=1,
    method="default",
)

print("LBP library shape:", lbp_output.shape)
print("LBP my shape:     ", my_lbp_output.shape)

mse = np.mean((lbp_output - my_lbp_output) ** 2)
correlation = np.corrcoef(lbp_output.ravel(), my_lbp_output.ravel())[0, 1]

print(f"Mean Squared Error: {mse:.12f}")
print(f"Correlation: {correlation:.12f}")
