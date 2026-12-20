# TalkingHead-1KH portrait assignments

[Open all 50 assignments](assignments.csv) · [한국어 설명](#사진-배정표-읽는-법)

Each row describes one source audio clip. Filenames are identifiers, with leading
zeros preserved. For example, the first row reads as follows.

| Audio | Test portrait | MUTE and FB ① | FB ② | FB ③ | FB ④ |
| --- | --- | --- | --- | --- | --- |
| 0002.wav | 0002.png | 0034.png | 0051.png | 0017.png | 0050.png |

For that clip, MUTE uses portrait 0034. The four-portrait FB objective uses
0034, 0051, 0017 and 0050. In the four-portrait MUTE + FB run, the MUTE term
uses 0034 and the FB term uses all four. The test portrait is 0002 across all
methods. The assignments stay fixed over all 50 optimization steps.

The holdout is **per waveform**. A test image may serve as an optimization
image for a different waveform. The check covers portrait IDs and the published
PNG hashes. It does not establish identity disjointness across people.
There are 200 assignments from a shared pool of 50 portraits. This directory
reproduces the assignment step only. It contains no media or model weights.

## Reproduce the assignments

Run from the repository root with Python 3.9 or newer. The default command
uses the standard library and needs no GPU, network access or dataset download.

```sh
python portrait-pairs/reproduce.py
```

The script verifies the published [clip manifest](../mig-eval50/clips.csv),
reconstructs each four-portrait set, and checks every row of the CSV.
Use `--write` to regenerate the CSV. If NumPy is installed, add
`--verify-seed` to replay the first random permutation from the sorted IDs.

1. Reserve the same-ID portrait for evaluation. Use the manifest's `donor`
   for the first optimization portrait. [The original pairing script](../scripts/prepare_th1kh.py)
   seeds NumPy's `default_rng` with 0 and keeps drawing permutations until
   no clip maps to its own ID. Every portrait is used exactly once in column ①.
2. Exclude the test ID and column ①. For each of the 48 remaining candidates,
   calculate the SHA-256 hex digest of the ASCII text `42/<clip>/<candidate>`.
   Sort the digests in ascending order and take the first three IDs.
   For example, the key for 0002 and 0051 is `42/0002/0051`. This matches
   the [four-portrait builder](../mig-multi/build.py).
3. Confirm that the test image and the four optimization images have five
   distinct file hashes for each clip. The expected check is 50 clips,
   200 assignments and zero same-clip overlaps.

## 사진 배정표 읽는 법

[50개 전체 표](assignments.csv)에서 한 줄이 음성 하나입니다. 파일명은 데이터를 찾기 위한 ID입니다.

- `audio`는 입력 음성, `eval_portrait`는 테스트 사진입니다.
- `mute_and_fb1`은 MUTE에서 쓴 사진이자 FB의 첫 사진입니다.
- `fb2`, `fb3`, `fb4`는 FB에서 추가로 쓴 세 장입니다.
- 네 장을 사용하는 MUTE + FB에서 MUTE 손실에는 첫 사진을, FB 손실에는 네 장을 사용합니다.

예를 들어 0002번 음성의 최적화에는 0034·0051·0017·0050번을 쓰고 테스트에는
0002번을 씁니다. 첫 사진은 시드 0의 일대일 무작위 배정으로 정합니다.
추가 세 장은 위의 해시 순서로 정하며 PGD 갱신 도중에 바꾸지 않습니다.

사진을 분리하는 단위는 음성 한 개입니다. 다른 음성의 최적화에는 같은 사진이 쓰일 수 있습니다.
확인 대상은 이미지 ID와 파일 해시입니다. 인물의 실제 신원까지 검증한 것은 아닙니다.
프로젝트 루트에서 `python portrait-pairs/reproduce.py`를 실행하면 원본 사진이나
음성 없이도 전체 배정표를 검증할 수 있습니다.
