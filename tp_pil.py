from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import matplotlib.pyplot as plt
import os

# créer dossier results
os.makedirs("results", exist_ok=True)

# charger image
img = Image.open("image.jpg")

# affichage
plt.figure()
plt.imshow(img)
plt.axis("off")
plt.title("Image originale")

# sauvegarde
img.save("results/image_originale.png")
plt.show()


# redimensionnement
img_resize = img.resize((300, 150))

plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.imshow(img)
plt.title("Originale")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_resize)
plt.title("Redimensionnée")
plt.axis("off")

img_resize.save("results/image_redimensionnee.png")
plt.show()


# luminosité
enhancer = ImageEnhance.Brightness(img)
img_bright = enhancer.enhance(1.5)

plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.imshow(img)
plt.title("Originale")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_bright)
plt.title("Luminosité augmentée")
plt.axis("off")

img_bright.save("results/image_luminosite_augmente.png")
plt.show()


# niveaux de gris
img_gray = img.convert("L")

plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.imshow(img, cmap="gray")
plt.title("Originale")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_gray, cmap="gray")
plt.title("Gris")
plt.axis("off")

img_gray.save("results/image_gris.png")
plt.show()



# binarisation
T = 128
img_binary = img_gray.point(lambda p: 255 if p > T else 0)

plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.imshow(img_gray, cmap="gray")
plt.title("Gris")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_binary, cmap="gray")
plt.title("Binaire")
plt.axis("off")

img_binary.save("results/image_binarisee.png")
plt.show()



# contours
img_edges = img_gray.filter(ImageFilter.FIND_EDGES)

plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.imshow(img_gray, cmap="gray")
plt.title("Gris")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_edges, cmap="gray")
plt.title("Contours")
plt.axis("off")

img_edges.save("results/image_contours.png")
plt.show()



# flou gaussien
img_blur1 = img_gray.filter(ImageFilter.GaussianBlur(radius=1))
img_blur2 = img_gray.filter(ImageFilter.GaussianBlur(radius=2))
img_blur3 = img_gray.filter(ImageFilter.GaussianBlur(radius=3))

plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(img_blur1, cmap="gray")
plt.title("Blur r=1")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(img_blur2, cmap="gray")
plt.title("Blur r=2")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(img_blur3, cmap="gray")
plt.title("Blur r=3")
plt.axis("off")

img_blur3.save("results/image_flou_gaussien.png")
plt.show()



# histogramme
hist = img_gray.histogram()

plt.figure()
plt.plot(hist)
plt.title("Histogramme de l'image grise")
plt.xlabel("Niveaux de gris")
plt.ylabel("Nombre de pixels")
plt.show()




# egalisation
img_eq = ImageOps.equalize(img_gray)

plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.imshow(img_gray, cmap="gray")
plt.title("Avant égalisation")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_eq, cmap="gray")
plt.title("Après égalisation")
plt.axis("off")

img_eq.save("results/image_egalisee.png")
plt.show() 
