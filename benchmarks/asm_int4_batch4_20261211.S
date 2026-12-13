// Experimental AArch64 Cortex-A76 batch-four INT4 dot product, one output row.
// x0: weights, x1: quantized activations, x2: activation scales,
// w3: block count, w4: activation stride, x5: four output floats.
.text
.arch armv8.2-a+dotprod
.p2align 4
.global littlebit_asm_int4_row_batch4
.type littlebit_asm_int4_row_batch4, %function
littlebit_asm_int4_row_batch4:
    add x6, x1, w4, uxtw
    add x7, x6, w4, uxtw
    add x8, x7, w4, uxtw
    add x9, x2, w3, uxtw #2
    add x10, x9, w3, uxtw #2
    add x11, x10, w3, uxtw #2
    movi v0.16b, #15
    movi v1.16b, #8
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
1:
    ldr s16, [x0]
    ldur q2, [x0, #4]
    add x0, x0, #20
    and v3.16b, v2.16b, v0.16b
    ushr v2.16b, v2.16b, #4
    sub v3.16b, v3.16b, v1.16b
    sub v2.16b, v2.16b, v1.16b

    ldp q18, q19, [x1], #32
    movi v20.4s, #0
    sdot v20.4s, v3.16b, v18.16b
    sdot v20.4s, v2.16b, v19.16b
    addv s20, v20.4s
    scvtf s20, s20
    fmul s20, s20, s16
    ldr s21, [x2], #4
    fmadd s4, s20, s21, s4

    ldp q18, q19, [x6], #32
    movi v20.4s, #0
    sdot v20.4s, v3.16b, v18.16b
    sdot v20.4s, v2.16b, v19.16b
    addv s20, v20.4s
    scvtf s20, s20
    fmul s20, s20, s16
    ldr s21, [x9], #4
    fmadd s5, s20, s21, s5

    ldp q18, q19, [x7], #32
    movi v20.4s, #0
    sdot v20.4s, v3.16b, v18.16b
    sdot v20.4s, v2.16b, v19.16b
    addv s20, v20.4s
    scvtf s20, s20
    fmul s20, s20, s16
    ldr s21, [x10], #4
    fmadd s6, s20, s21, s6

    ldp q18, q19, [x8], #32
    movi v20.4s, #0
    sdot v20.4s, v3.16b, v18.16b
    sdot v20.4s, v2.16b, v19.16b
    addv s20, v20.4s
    scvtf s20, s20
    fmul s20, s20, s16
    ldr s21, [x11], #4
    fmadd s7, s20, s21, s7

    subs w3, w3, #1
    b.ne 1b
    stp s4, s5, [x5]
    stp s6, s7, [x5, #8]
    ret
.size littlebit_asm_int4_row_batch4, .-littlebit_asm_int4_row_batch4
.section .note.GNU-stack,"",%progbits
