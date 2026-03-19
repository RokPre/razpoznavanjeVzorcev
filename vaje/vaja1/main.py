import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import kurtosis
from scipy.stats import skew
from skimage.feature import hog
from skimage.feature import local_binary_pattern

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

    # --- gradients (same as library) ---
    gradiants_x = np.zeros((image_height, image_width))
    gradiants_y = np.zeros((image_height, image_width))

    gradiants_x[:, :-1] = np.diff(grayscale_image, axis=1)
    gradiants_y[:-1, :] = np.diff(grayscale_image, axis=0)

    # --- magnitude and orientation (match library exactly) ---
    amplitudes = np.sqrt(gradiants_x ** 2 + gradiants_y ** 2)
    angles = np.arctan2(gradiants_y, gradiants_x + 1e-15) * (180 / np.pi) + 90

    # --- cells ---
    cell_count_h = image_height // cell_size
    cell_count_w = image_width // cell_size

    histograms = np.zeros((cell_count_h, cell_count_w, bin_count))

    # --- histogram computation (match library logic) ---
    for i in range(bin_count):
        lower = 180 / bin_count * i
        upper = 180 / bin_count * (i + 1)

        tmp_angles = np.where(angles < upper, angles, 0)
        tmp_angles = np.where(angles >= lower, tmp_angles, 0)

        mask = tmp_angles > 0
        temp_amp = np.where(mask, amplitudes, 0)

        filtered = uniform_filter(temp_amp, size=(cell_size, cell_size))
        histograms[:, :, i] = filtered[cell_size // 2::cell_size, cell_size // 2::cell_size].T.copy()

    # --- block normalization (cells_per_block = (1,1)) ---
    normalised_blocks = np.zeros_like(histograms)

    for x in range(cell_count_h):
        for y in range(cell_count_w):
            block = histograms[x:x + 1, y:y + 1, :]
            eps = 1e-5
            normalised_blocks[x, y, :] = block / np.sqrt(block.sum() ** 2 + eps)

    return normalised_blocks.ravel()


random_index = np.random.choice(len(ucni_vzorci))

fd_sk, hog_image_sk = hog(
    ucni_vzorci[random_index],
    orientations=HOG_BIN_COUNT,
    pixels_per_cell=(HOG_CELL_SIZE, HOG_CELL_SIZE),
    cells_per_block=(1, 1),
    visualize=True,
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
