---
title: Lab 2 Part 1 — Segmentation takeaways
tags:
  - comp0241
  - lab2
  - segmentation
aliases:
  - Lab 2 Part 1
---

# Lab 2 Part 1: Segmentation takeaways

Source: [Lab2.ipynb](Lab2.ipynb), Tasks 1–3, and the images in `dataset/`.

Part 1 segments an image by grouping pixels. Each task tightens what “grouped” means.

> [!abstract] Three ways of grouping
> - **K-means** groups pixels that look similar, anywhere in the image.
> - **Region growing** groups pixels that look similar and can be reached from a chosen seed.
> - **Connected components** groups every touching foreground blob, after the image has already been split into foreground and background.

## The shared image

![[sample_image.jpg|280]]

`sample_image.jpg` is a blue jay, 244×233. The bird is light blue-grey and the background is dark green. Grey values run from 16 to 255, median 80.

| Cut | Share of pixels |
| --- | --- |
| Brighter than 50 | 98% |
| Brighter than 100 | 41% |

That gap is the reason a threshold of 50 and a threshold of 100 behave so differently later.

> [!warning] Two intensity scales in one notebook
> The first load divides by 255, so `img` and `gray_img` lie in 0–1. The Task 2 reload stores `gray_img` in 0–255 and overwrites the name. Saved outputs were produced at different times: the k = 10 centres are on the 0–255 scale, and the k = 3 centres are on the 0–1 scale. Read every threshold and every centre in the units of the array that cell actually saw.

## Task 1: K-means

### What the algorithm uses

Each pixel is a point: one number in grey, three in RGB. The lab steps are:

1. Place k centres.
2. Label each pixel with its nearest centre.
3. Move each centre to the mean of the pixels that chose it.
4. Repeat until the centres stop moving.

Position is never used. One label can be several disconnected pieces. A bright feather and an equally bright background pixel share a label. On this photo, k-means is colour quantisation drawn as a segmentation.

### Task 1.1 — sklearn, k = 2

Grey image, flattened to one column, `KMeans(n_clusters=2, random_state=0)`, on the 0–1 array.

| Cluster | Centre (0–1) | About (0–255) | What it catches |
| --- | --- | --- | --- |
| Bright | 0.762 | 194 | Lit plumage |
| Dark | 0.289 | 74 | Background, and the dark eye |

The eye joins the background because it is dark. Shading on the head is flattened into one of the two levels.

RGB, same k, printed centres:

| Cluster | (R, G, B) | Reading |
| --- | --- | --- |
| Bright | (0.822, 0.753, 0.729) | Pale, slightly warm grey — lit feathers |
| Dark | (0.238, 0.326, 0.222) | Darker, and greener — background |

The green channel is what grey k-means cannot use. Two regions of the same colour still receive one label, because the feature has no position in it.

### Task 1.2 — own implementation

`my_kmeans` and `my_kmeans_vec` take a grey image. `my_kmeans_rgb` takes RGB.

- **Initialisation.** Centre i is the pixel at `(row_step * i, col_step * i)`, with `row_step = H // k` and `col_step = W // k`. Deterministic, and a thin sample: for large k the diagonal can miss a mode (the brightest highlight, the eye) and can drop two centres on similar colours. An empty cluster is left where it is. It is not reseeded.
- **Assignment.** Grey uses absolute difference. RGB uses squared Euclidean distance with R, G, and B weighted equally. On a grey image the two distances rank neighbours the same way, so the grey code is comparable to sklearn. On RGB, equal channel weights split hues whose luminance is similar.
- **Stopping.** Largest centre movement below `1e-3`, or 50 iterations. On a 0–1 image, `1e-3` is 0.1% of the range. On a 0–255 image it is a tiny fraction of one grey level, so the iteration cap is much more likely to bind.

### What the saved runs show

`my_kmeans(gray_img, 10)` printed centres from about 53 to 234:

`53.5, 67.3, 77.0, 90.4, 117.4, 146.0, 172.9, 190.1, 207.7, 233.8`

Those are 0–255 numbers, so this output does not come from the normalised array in the first load cell. Ten centres slice the bird into brightness bands. The crest, the cheek, and a background patch of the same brightness share a label.

`my_kmeans_vec(gray_img, 3)` printed `0.281, 0.626, 0.824`. Those match the 0–1 image. The dark centre lines up with sklearn’s 0.289. Sklearn’s single bright centre (0.762) is split into a mid tone and a highlight. The k = 10 figure and the k = 3 figure are different runs on different scales.

`my_kmeans_rgb(img, 16)` printed 16 centres. Most are near-neutral greys at different brightness, from about `(0.15, 0.22, 0.14)` up to about `(0.95, 0.95, 0.95)`, plus a few greener ones. Extra clusters are spent on luminance steps. The brightest centres sit close together, all pale grey. k = 16 draws contours of the lighting on the head. The bird-versus-background cut was already available at k = 2.

### Takeaways

- k is a choice about the surfaces you want to keep apart. A small k merges the eye into the background. A large k breaks one shaded surface into bands.
- The picture is a label image. Past k = 2 it needs a colour map: the integer 3 is an arbitrary id.
- A comparison with sklearn needs the same scale, the same k, and a distance that ranks neighbours the same way. The diagonal sample and sklearn’s default k-means++ init can still finish at different centres.
- Moving to RGB changes the feature. The loop is the same assign-and-average. The gain on this photo is the green background.

## Task 2: Region growing

### The walk

Start at one seed. Visit neighbours through a queue (breadth-first). Keep a neighbour that passes the test. Stop when the queue is empty. The output is binary: 1 on the grown region, 0 elsewhere.

One call returns one region, the accepted pixels connected to that seed. Another object of the same colour, separated by a gap, stays background.

### The test in `region_growing`

A neighbour is kept when its intensity is **greater than** `thresh`. The seed only chooses which piece to return. The result is the connected component of `{pixels brighter than thresh}` that contains the seed.

- A seed below `thresh` is still marked 1. Its neighbours fail, so the region is that single pixel.
- A bridge of pixels above `thresh` joins two objects. That is leakage.
- `connectedness=4` uses edge neighbours. `8` also uses diagonals.

### First run

Seed `(x, y) = (100, 100)`, `thresh = 50`, 4-connectivity, grey values in 0–255. In the function, `x` is the column and `y` is the row, so this is row 100, column 100. Intensity there is 177, on the bright head.

`thresh = 50` passes 98% of the pixels. The flood can leave the bird along any path that stays above 50. The darkest pixel, at row 112, column 121, is a hole the flood can go around. A cut near 100 matches the image better: 41% of pixels pass, and much of the green background falls below it.

### Choosing the seed

The lab asks which of three choices is better.

- **Random.** The median pixel is 80, so a random pixel is often background. From a dark seed the “brighter than thresh” test either stays on that pixel or, when the seed itself is above the cut, grows a background region.
- **Histogram, then a pixel above a chosen level.** This is the systematic choice. `plt.hist(gray_img)` on the 2D array histograms each of the 233 columns separately (233 bar containers, bins from 16 to 255). The histogram to read is `gray_img.ravel()`. It has a dark mass (background) and a brighter mass (bird). A threshold in the gap, around 100, is justified. The pixel you then pick can still be a bright speck of background: the histogram chooses the level more reliably than it chooses the object.
- **A click.** This is the right tool when the goal is one object and intensity is ambiguous. Both `ginput` calls printed `[]`. No click was stored. Later runs still use `(100, 100)`, which happens to lie on the head.

### Accepting a neighbour

- **Fixed threshold.** Same decision at every pixel. The grow absorbs the whole connected superlevel set, including a slow ramp that never drops below `thresh`. The lab’s suggested variant is to compare with the seed’s own intensity, or with a band around it. A band rejects neighbours that are much brighter and neighbours that are much darker.
- **Distance to the running mean** (`region_growing_avg`). Each step adds the frontier pixel closest to the current mean, and stops when that pixel is farther than `dist_thresh`. A sharp jump stops the grow. The mean drifts as pixels are added, so a slow shade gradient can still cross a boundary one pixel at a time. The stop is consistent: once the closest frontier pixel is too far, every other frontier pixel is farther.

> [!warning] The comparison cell uses two different scales
> That cell calls the fixed test with `thresh = 0.5` and the mean test with `dist_thresh = 0.1`, on the 0–255 image. The minimum grey value is 16, so the fixed test fills the frame. A tolerance of 0.1 grey levels stops the mean test within a few pixels. The figure sets a flood next to a speck. A fair pair is tens of grey levels on this array (`50` and `100` already appear elsewhere), or a few hundredths on the 0–1 array.

### 4-connectivity and 8-connectivity

The following cell grows from `(100, 100)` with `thresh = 100`, once with 4 neighbours and once with 8. This is the run whose threshold matches the 41% / 98% split. 8-connectivity treats a diagonal touch as a join, so it can bridge a one-pixel gap in the plumage and it can leak through a diagonal contact with the background. The axis titles say `k=4` and `k=8`. That k is connectedness.

### More than one region

One seed returns one component. Further regions need their own seeds: clicks, one seed per histogram mode, or a grid. A new label for each seed, started at every foreground pixel that is still unlabeled, is connected-component labeling. That is the step into Task 3.

## Task 3: Connected components

### What gets labeled

Input is binary. Any nonzero pixel is foreground. Each connected foreground blob gets its own integer. Label 0 stays background.

The lab notes describe a depth-first walk, repeated for every blob. The function does the same labeling by growing a mask: dilate by the 4- or 8-neighbour offsets, clip to the foreground, and stop when the mask stops changing. Search order does not change membership. The neighbour set does.

`colourize` paints labels with a fixed random palette and paints label 0 black. Similar colours can land on different labels, so the colour picture should be read together with the label count.

### Jay, `gray > 100`

![[sample_image.jpg|220]]

Foreground is the bright 41%. Components are pieces of plumage and any bright background that survives the cut. Several pieces belong to one bird. This is a weak demonstration, which the notebook says: the objects are not separate blobs of one binary value. The direction of the test is a prior. The bird is the bright thing, so the test is “greater than”.

### Geese, `gray < 100`

![[gooses.jpg|420]]

`gooses.jpg` is 292×612, black silhouettes on white (0 and 255). The objects are dark, so the test flips to “less than”.

| Connectivity | Components | What they are |
| --- | --- | --- |
| 4 | 18 | 16 bird bodies (371–768 pixels) and two single-pixel specks |
| 8 | 16 | The same 16 bodies. Each speck joins a bird along a diagonal |

No two bird bodies share a component under 8-connectivity. The count drops because the specks at `(row 92, col 533)` and `(row 101, col 459)` touch a bird only at a corner. This is the clean case: dark objects, gaps of background, one component each once specks are ignored.

### Candy count

The marked task: count the candies in `candy1.jpeg`, show each step, justify the parameters and the prior, report the number, then run `candy2.jpeg` with those parameters unchanged and say what would have to change.

![[candy1.jpeg|320]] ![[candy2.jpeg|320]]

#### Pipeline

1. Read both JPEGs (each 2048×2048) and convert BGR to RGB for display.
2. Grey conversion: `cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)`. `img_rgb` is already RGB, so the BGR weights land on the wrong channels: `0.114 R + 0.587 G + 0.299 B`. Red is under-weighted and blue is over-weighted. Against a correct grey image the mean absolute difference is about 8.6 levels on both photos. Yellow (high R) becomes darker and blue (high B) becomes lighter, which is enough to move pixels across a threshold of 120.
3. Foreground = `grey < 120`. Prior: the table is bright and the candies are darker discs. On a correct grey image, candy 1 has mean 175, minimum 10, maximum 249, so 120 sits between a typical candy body and the table. Specular highlights exceed 120 and become holes. A dark shell usually stays connected around a highlight. A yellow candy whose body is itself near 120 can break up.
4. Label with 4-connectivity.
5. Drop label 0 and every component smaller than `N = 200` pixels. The printed line is this filter.

#### Candy 1

The cell prints **18**. The notebook comment says the true number is 19 and that two candies were merged.

A visual count is 19: 4 brown, 4 yellow, 4 orange, 3 red, 2 green, 2 blue.

| | |
| --- | --- |
| Components before the area cut | 550 |
| Kept (`area ≥ 200`) | 18 |
| Kept areas | 30,345 … 104,151 |
| Largest kept | 104,151 (next is 80,349) |
| Largest discarded speck | 173 |

`N = 200` sits in a wide gap, so on this image the area cut removes highlight crumbs, not candies. The oversized largest blob fits the notebook’s merge: one pair joined, 18 components for 19 candies.

A correct channel order, same `T` and `N`, keeps 19 regions. Two of those are small (10,754 and 248 pixels), and 248 only just clears 200. The count of 19 includes a fragment and a speck. The swapped red and blue weights change which colours fall under 120. The notebook’s grey image leaves 18 solid discs. Correcting the conversion and keeping `T = 120` and `N = 200` does not by itself yield 19 clean candies.

Why the parameters are defensible on candy 1:

- **Polarity.** Candies are darker than the table, so `grey < T`.
- **T = 120.** Background mean near 175, bodies far darker, highlights allowed to drop out.
- **N = 200.** Discs on a 2048×2048 image cover tens of thousands of pixels. Specks here are under 200. `np.bincount` on the label image is how that gap is found.
- **4-connectivity.** The discs are separated by visible background.

#### Candy 2, same parameters

The notebook draws candy 2 through the same threshold and labeling. The numeric filter is printed only for image 1. Applying it unchanged (same grey conversion, `T = 120`, `N = 200`, 4-connectivity) keeps **6** components:

| Area (pixels) | Reading, against a ~60k candy from image 1 |
| --- | --- |
| 56,858 | One candy |
| 61,451 | One candy |
| 65,994 | One candy |
| 116,669 | A merged group |
| 255,093 | A merged group |
| 720,765 | A merged group, about ten candies of dark pixels |

The largest discarded speck is 53 pixels, so `N` is still removing crumbs. Touching candies and the dark shadow between them are one foreground set. The count is a count of piles.

#### What has to change for candy 2

- **Break thin bridges before labeling.** Opening (erosion, then dilation) with a small disc cuts a shadow link a few pixels wide. A large structuring element eats candies and splits highlights into extra pieces.
- **Split large blobs with a shape prior.** Distance transform, then watershed, with markers at the peaks of the distance (the candy centres). Image 1’s unmerged components have a median area of about 60,000 pixels. A component several times that size is the one to split.
- **Use colour, not only luminance.** Yellow and orange sit close to a light table in grey level. Saturation, or distance from the background colour in RGB, keeps a bright yellow candy that a grey cut of 120 punches holes in.
- **Retune `T`, or use a local threshold.** Candy 2’s grey mean is about 160, against 175 for candy 1, and the candies shadow each other. The gap that justified 120 on candy 1 is not present everywhere on candy 2.
- **Re-estimate `N` from the new area list.** After a watershed, highlight fragments come back and the speck-to-candy gap can move.

## How the three tasks fit together

> [!summary] Where the decision sits
> - **K-means** answers “which pixels look alike?” and gives one label to every pale feather and every equally pale background pixel.
> - **Region growing** answers “which pixels look alike and touch this seed?” The seed and the acceptance test choose the object. One seed returns one object.
> - **Connected components** answers “in this binary image, how many separate blobs are there?” The judgment has moved into the binarisation: the threshold, the channel weights, bright-object versus dark-object, and the connectivity. The step from 19 candies to 18, and from a crowded pile to 6 blobs, is already in that binary image. Labeling counts whatever the threshold glued together.
