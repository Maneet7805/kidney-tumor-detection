# Lecturer questions: checklist (Tumor A)

Tick a box when it is settled. Only the "To ask" section goes to the lecturer.

## To ask in class (short, in this order)
- [x] **75%:** ANSWERED 11 Dec: average over the TRAINING images; test may be lower. Was: Is 75% the average Dice over my test images, or must every test image reach 75%?
  - Recording, checked: "for 40 image ... you would calculate the [average?]" (garbled) suggests an average; but "find image and ... accuracy is 50% ... you did something wrong" sounds per image. The user heard it in class as the average (2026-12-11); ask only to confirm.
- [x] **Confirm my Phase 2 methods** ANSWERED: any algorithm from the Ch. 7 diagram is fine. Was: (just to be safe):** "For Phase 2 I'm using Multi-Otsu, and seeded region growing from the blob's centroid with a texture check. Is that okay?"
  - All are on the Ch. 7 slides (slide 64) or Lab 10, so this is a confirmation, not a permission request.
- [x] **Failed images in the report:** ANSWERED: yes, include them and explain why they failed. Was: "My first image set failed (Dice about 0.3) because the tumour was hard to see, so I switched to images where it is clearly visible. Should my critical analysis cover that first set, or only failures within my final set?"

## Already answered by the recorded briefing (do not ask)
- [x] **Which enhanced image goes to Phase 2:** the best by average PSNR and CNR, with a reason (the two can disagree). → Our pick: anisotropic diffusion, chosen on the training slices.
- [x] **Partner algorithms:** every member uses different algorithms, except HE and CLAHE. If yours fails, you may also use a friend's, with a reason.
- [x] **Doctors' kidney mask as the search area:** no. Masks are only for checking results.
- [x] **Is failing 75% okay with analysis:** no, "I will not accept less than this".
- [x] **Phase 3 masks:** features come from your own segmented mask.
- [x] **Phase 3 "no tumour" rows:** add rows of all zeros with label 0, or 10–20 images without a tumour.
- [x] **Which images go through Phase 1 and 2:** all your images; the 40 train / 10 test split (minimum, more is fine) is for the Phase 3 classifier. Choosing settings on training slices only is stricter, so fine.
- [x] **Choosing images:** yes. "Try to use images that contain the organ you are searching for"; the brief adds: different patients from other members. Our rule (biggest tumour per patient) goes in the report.

## Decided by us (no question needed)
- [x] **Teammate's kidney code:** not used, so not asked. The brief makes each member isolate the kidney with their own morphology (Phase 2 step 1), so we build our own search area. Teammate code only if ours fails, with a reason.
- [x] **CNR regions:** tumour vs the healthy kidney around it. The reason is in the code and goes in the report.
