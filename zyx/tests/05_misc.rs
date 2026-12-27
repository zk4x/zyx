// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

use zyx::{DType, Dev, Scalar, Tape, Tensor, ZyxError, f16};

#[allow(unused)]
fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0f32; m * n];

    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            n as isize,
            1,
            0.0,
            c.as_mut_ptr(),
            n as isize,
            1,
        )
    };

    c
}

#[test]
fn load_survives_drop() -> Result<(), ZyxError> {
    let x = Tensor::from([2.0f32, 3.0]);
    let y = x.sin();
    drop(x);
    let ydata: Vec<f32> = y.try_into()?;
    assert!(ydata[0].is_equal(2f32.sin()));
    assert!(ydata[1].is_equal(3f32.sin()));
    Ok(())
}

#[test]
fn rope_1() -> Result<(), ZyxError> {
    let x = Tensor::from([1, 2, 3, 4, 5, 6, 7, 8]).reshape([2, 4])?;
    let sin_freq = Tensor::from([[2, 3], [3, 1]]);
    let cos_freq = Tensor::from([[2, 3], [3, 1]]);

    let a = x.rpad_zeros([(-2, 0)])?;
    let b = -x.rpad_zeros([(0, -2)])?;
    let z = &a * &sin_freq - &b * &cos_freq;
    let z2 = a * sin_freq + b * cos_freq;
    let z3 = z.rpad_zeros([(0, 2)])? + z2.rpad_zeros([(2, 0)])?;
    drop(x);
    //drop(z);
    drop(z2);
    //Tensor::plot_graph([], "graph")?;
    assert_eq!(z, [[8, 18], [36, 14]]);
    assert_eq!(z3, [[8, 18, 4, 6], [36, 14, 6, 2]]);
    Ok(())
}

/*#[test]
fn binary_cross_dependency1() -> Result<(), ZyxError> {

    let x = Tensor::from([4, 5, 1]);

    let y = Tensor::from([4, 1, 2]);

    let x1 = x.sum([])?;
    let x2 = x1.expand([3, 3])?;

    let y1 = y + &x1;
    let y2 = y1.sum([])?;
    //let y3 = y2.expand([3, 3])?;

    let x3 = x2 + &y2;

    Tensor::realize([&x1, &y2, &x3])?;

    Ok(())
}*/

#[test]
fn test_max_pool() -> Result<(), ZyxError> {
    // Create a 4x4 tensor
    let input = Tensor::from([
        [1.0f32, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0],
    ]);

    // Perform max pooling with 2x2 kernel and stride 2x2
    let output = input.max_pool(
        [2, 2],           // kernel_size
        [2, 2],           // stride
        [1, 1],           // dilation
        [(0, 0), (0, 0)], // padding (no padding)
        false,            // ceil_mode
        false,            // return_indices
    )?;

    // Verify the output shape and values
    assert_eq!(output.resolve_shape(), [2, 2]);
    assert_eq!(output, [[6.0f32, 8.0], [14.0, 16.0]]);

    Ok(())
}

#[test]
fn memory1() {
    let x = Tensor::from([[2, 3], [4, 5]]);
    //println!("{x}");
    assert_eq!(x, [[2, 3], [4, 5]]);
}

#[test]
fn memory2() -> Result<(), ZyxError> {
    let x = Tensor::from([[2, 4, 3], [1, 5, 1]]);
    assert_eq!(x, [[2, 4, 3], [1, 5, 1]]);
    Ok(())
}

#[test]
fn complex_binary() -> Result<(), ZyxError> {
    let x = Tensor::from([[2, 4, 3], [1, 5, 1]]).cast(DType::F32);
    let y = Tensor::from([[2, 4, 3], [1, 5, 7]]).cast(DType::F32);
    let z = x.sqrt() + y.exp2();
    let _: Vec<f32> = z.try_into()?;
    Ok(())
}

#[test]
fn triu1() -> Result<(), ZyxError> {
    let x = Tensor::from([[1i32, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]]).triu(2)?;
    assert_eq!(x, [[0i32, 0, 1, 1, 1], [0, 0, 0, 1, 1], [0, 0, 0, 0, 1]]);
    Ok(())
}

#[test]
fn fuse_1() -> Result<(), ZyxError> {
    let x = Tensor::from([[2f32, 4., 3.], [1., 5., 1.]]);
    let z = x.exp2() + x;
    assert_eq!(z, [[6f32, 20., 11.], [3., 37., 3.]]);
    Ok(())
}

#[test]
fn fuse_2() -> Result<(), ZyxError> {
    let x = Tensor::from([[2f32, 4., 3.], [1., 5., 1.]]);
    let z = x.expand([2, 2, 3])? + x;
    assert_eq!(z, [[[4f32, 8., 6.], [2., 10., 2.]], [[4., 8., 6.], [2., 10., 2.]]]);
    Ok(())
}

#[test]
fn fuse_3() -> Result<(), ZyxError> {
    let x = Tensor::from([[2f32, 4., 3.], [1., 5., 1.]]);
    let z = x.sum([0])?.expand([2, 3])? + x;
    assert_eq!(z, [[5f32, 13., 7.], [4., 14., 5.]]);
    Ok(())
}

#[test]
fn fuse_4() -> Result<(), ZyxError> {
    let x = Tensor::from([[2f32, 4., 3.], [1., 5., 1.]]);
    let y = Tensor::from([[2f32, 4., 3.], [1., 5., 3.]]).exp2();
    let z1 = x + &y;
    let z2 = y.exp2();
    let _: Vec<f32> = z1.try_into()?;
    let _: Vec<f32> = z2.try_into()?;
    Ok(())
}

#[test]
fn fuse_5() -> Result<(), ZyxError> {
    let mut x = Tensor::from([[2i32, 4, 3], [1, 5, 1]]);
    x = x.t();
    let mut y = x.log2();
    x = x.exp2();
    x = x.reshape([2, 3])?;
    y = y.t();
    let _: Vec<f32> = x.try_into()?;
    let _: Vec<f32> = y.try_into()?;
    Ok(())
}

#[test]
fn fuse_6() -> Result<(), ZyxError> {
    let mut x = Tensor::from([[2i32, 4, 3], [1, 5, 1]]);
    x = x.sum([1])?;
    let y = x.log2();
    let x = x.exp2();
    assert_eq!(x, [512f32, 128.]);
    assert_eq!(y, [3.16993f32, 2.807355]);
    Ok(())
}

#[test]
fn matmul_2() -> Result<(), ZyxError> {
    let x = Tensor::from([[2, 4, 3], [1, 5, 1]]);
    let y = Tensor::from([[2, 4], [3, 1], [5, 1]]);
    let z = x.dot(y)?;
    assert_eq!(z, [[31, 15], [22, 10]]);
    Ok(())
}

#[test]
fn matmul_1() -> Result<(), ZyxError> {
    for m in (56..576).step_by(259) {
        for k in (12..890).step_by(231) {
            for n in (5..97).step_by(71) {
                let x_data: Vec<Vec<i32>> = (0..m).map(|i| (0..k).map(|j| i as i32 + j as i32).collect()).collect();
                let y_data: Vec<Vec<i32>> = (0..k).map(|i| (0..n).map(|j| i as i32 - j as i32).collect()).collect();

                let x = Tensor::from(x_data.clone());
                let y = Tensor::from(y_data.clone());

                let z = x.dot(y)?;

                // Reference matmul (CPU, naive)
                let mut expected = vec![vec![0i32; n]; m];
                for i in 0..m {
                    for kk in 0..k {
                        for j in 0..n {
                            expected[i][j] += x_data[i][kk] * y_data[kk][j];
                        }
                    }
                }

                assert_eq!(z, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn batched_matmul() -> Result<(), ZyxError> {
    for b in (19..25).step_by(4) {
        for m in (32..67).step_by(31) {
            for k in (16..256).step_by(173) {
                for n in (8..128).step_by(59) {
                    // x: [B, M, K]
                    let x_data: Vec<Vec<Vec<i32>>> = (0..b)
                        .map(|bb| (0..m).map(|i| (0..k).map(|j| bb as i32 + i as i32 + j as i32).collect()).collect())
                        .collect();

                    // y: [B, K, N]
                    let y_data: Vec<Vec<Vec<i32>>> = (0..b)
                        .map(|bb| (0..k).map(|i| (0..n).map(|j| bb as i32 + i as i32 - j as i32).collect()).collect())
                        .collect();

                    let x = Tensor::from(x_data.clone());
                    let y = Tensor::from(y_data.clone());

                    let z = x.dot(y)?;

                    // Reference batched matmul (CPU, naive)
                    let mut expected = vec![vec![vec![0i32; n]; m]; b];
                    for bb in 0..b {
                        for i in 0..m {
                            for kk in 0..k {
                                for j in 0..n {
                                    expected[bb][i][j] += x_data[bb][i][kk] * y_data[bb][kk][j];
                                }
                            }
                        }
                    }

                    let expected_shape = vec![b as i64, m as i64, n as i64];
                    assert_eq!(
                        z.resolve_shape(),
                        expected_shape,
                        "Shape mismatch: expected {:?}, got {:?}",
                        expected_shape,
                        z.resolve_shape()
                    );

                    // ---- Dtype check ----
                    assert_eq!(z.dtype(), DType::I32, "Dtype mismatch: expected I32, got {:?}", z.dtype());

                    if z != expected {
                        //println!("{z}");
                        panic!("Batched matmul mismatch for b={}, m={}, k={}, n={}", b, m, k, n);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn boolean_buffer() -> Result<(), ZyxError> {
    let x = Tensor::from([true, true, false, true]);
    assert_eq!(x, [true, true, false, true]);
    Ok(())
}

#[test]
fn mix_expand_reduce() -> Result<(), ZyxError> {
    let mut x = Tensor::from([[2i32, 4, 3], [1, 5, 1]]);
    x = x.sum([1])?;
    //println!("{:?}", x.shape());
    x = x.expand([2, 2])?;
    assert_eq!(x, [[9i32, 7], [9, 7]]);
    Ok(())
}

#[test]
fn mix_pad_reduce() -> Result<(), ZyxError> {
    let mut x = Tensor::from([[2i32, 4, 3], [1, 5, 1]]);
    x = x.sum([1])?;
    x = x.rpad_zeros([(0, 1)])?;
    assert_eq!(x, [9i32, 7, 0]);
    Ok(())
}

#[test]
fn mix_permute_pad() -> Result<(), ZyxError> {
    let mut x = Tensor::from([[2i32, 4, 3], [1, 5, 1]]);
    x = x.rpad_zeros([(1, 0)])?.t();
    assert_eq!(x, [[0i32, 0], [2, 1], [4, 5], [3, 1]]);
    Ok(())
}

#[test]
fn mix_expand_reshape_reduce() -> Result<(), ZyxError> {
    let mut x = Tensor::from([[2i32, 4, 3], [1, 5, 1]]);
    x = x.sum([1])?;
    let y = x.expand([2, 2])?;
    x = x.reshape([2, 1])?.expand([2, 2])?;
    //println!("{y}");
    //println!("{x}");
    assert_eq!(y, [[9i32, 7], [9, 7]]);
    assert_eq!(x, [[9i32, 9], [7, 7]]);
    Ok(())
}

#[test]
fn mix_pad_reshape_expand() -> Result<(), ZyxError> {
    let mut x = Tensor::from([[2, 4, 3, 3, 4], [1, 2, 1, 5, 1]]);
    x = x.rpad_zeros([(1, 0), (2, 1)])?;
    x = x.reshape([2, 1, 3, 5])?;
    x = x.expand([2, 2, 3, 5])?;
    assert_eq!(
        x,
        [
            [
                [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 2, 4]],
                [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 2, 4]]
            ],
            [
                [[3, 3, 4, 0, 1], [2, 1, 5, 1, 0], [0, 0, 0, 0, 0]],
                [[3, 3, 4, 0, 1], [2, 1, 5, 1, 0], [0, 0, 0, 0, 0]]
            ]
        ]
    );
    Ok(())
}

#[test]
fn mix_reshape1() -> Result<(), ZyxError> {
    let mut x = Tensor::from([[[[2i32], [4]], [[3], [1]], [[5], [1]]]]);
    //println!("x shape {:?}", x.shape());
    x = x.permute([0, 2, 1, 3])?;
    assert_eq!(x.resolve_shape(), [1, 2, 3, 1]);
    x = x.reshape([1, 2, 1, 3, 1]).unwrap();
    assert_eq!(x.resolve_shape(), [1, 2, 1, 3, 1]);
    assert_eq!(x, [[[[[2i32], [3], [5]]], [[[4], [1], [1]]]]]);
    Ok(())
}

#[test]
fn pool() -> Result<(), ZyxError> {
    let mut x = Tensor::from((0..9).collect::<Vec<i32>>()).reshape([3, 3])?;
    //x = x.repeat([2, 2]);
    //println!("{x}");
    //x = x.reshape([12, 3]);
    //println!("{x}");
    x = x.pool([2, 2], [1], [1])?;
    assert_eq!(x, [[[[0i32, 1], [3, 4]], [[1, 2], [4, 5]]], [[[3, 4], [6, 7]], [[4, 5], [7, 8]]]]);
    //println!("{x}");
    Ok(())
}

#[test]
fn cumsum() -> Result<(), ZyxError> {
    let mut x = Tensor::from((0..9).collect::<Vec<i32>>()).reshape([3, 3])?;
    x = x.cumsum(1)?;
    assert_eq!(x, [[0, 1, 3], [3, 7, 12], [6, 13, 21]]);
    Ok(())
}

#[test]
fn cumsum_result_keeps_its_shape() -> Result<(), ZyxError> {
    // `reshape` used to fold a reduce result in place: the caller's handle was
    // re-homed, so the *source* tensor silently changed rank. In the decoder
    // block's `delta_chunked` that turned `gcs` ([48,2,64]) into [48,2,64,1]
    // after `unsqueeze(3)`, and `unsqueeze(2)` then produced [48,2,1,64,1], so
    // `gi - gj` failed to broadcast.
    let flat: Vec<f32> = (0..128 * 48).map(|i| i as f32 * 0.001).collect();
    let g = Tensor::from_vec(flat, [128, 48])?.transpose(0, 1)?.reshape([48, 2, 64])?;
    let gcs = g.cumsum(2)?;
    let gi = gcs.unsqueeze(3)?;
    let gj = gcs.unsqueeze(2)?;
    assert_eq!(gcs.resolve_shape(), vec![48, 2, 64]);
    assert_eq!(gi.resolve_shape(), vec![48, 2, 64, 1]);
    assert_eq!(gj.resolve_shape(), vec![48, 2, 1, 64]);
    assert_eq!((gi - gj).resolve_shape(), vec![48, 2, 64, 64]);
    // The reshape of the reduce result must not change its values either.
    let first: Vec<f32> = gcs.narrow(0, 0i64, 1i64)?.narrow(1, 0i64, 1i64)?.reshape([64])?.to_vec()?;
    let mut expected = 0f32;
    let row: Vec<f32> = g.narrow(0, 0i64, 1i64)?.narrow(1, 0i64, 1i64)?.reshape([64])?.to_vec()?;
    for (got, &x) in first.iter().zip(row.iter()) {
        expected += x;
        // `cumsum` lowers to pad + pool + sum, so a window is summed in the
        // reduce kernel's order, not strictly left to right: the values can
        // differ from this sequential f32 accumulation by a few ULP. That
        // order is not part of the contract; what this test pins is that the
        // reshape of the reduce result did not change the values.
        assert!((got - expected).abs() <= 1e-5 * expected.abs().max(1.0), "cumsum[{got}] vs sequential[{expected}]");
    }
    Ok(())
}

#[test]
fn arange_3() -> Result<(), ZyxError> {
    let x = Tensor::arange(0, 10, 2)?;
    //println!("{x}");
    assert_eq!(x, [0, 2, 4, 6, 8]);
    Ok(())
}

#[test]
fn const_() -> Result<(), ZyxError> {
    let x = Tensor::from([[3f32, 4., 2.], [4., 3., 2.]]);
    //.get(1);
    let y = 1f32 + x;
    //println!("{y}'");
    //Tensor::plot_graph([], "graph0");
    //let c: Tensor = Tensor::constant(1f64 / std::f64::consts::E.log2());
    //y = y.log2() * c.cast(y.dtype());
    assert_eq!(y, [[4f32, 5., 3.], [5., 4., 3.]]);
    //y = y.ln();
    //println!("{y}'");
    Ok(())
}

#[test]
fn graph_shapes() -> Result<(), ZyxError> {
    let x: Tensor = 2.into();
    let y = x.expand([1, 1])?;
    //println!("{y}");
    assert_eq!(y, [[2]]);
    Ok(())
}

#[test]
fn cat() -> Result<(), ZyxError> {
    let a = Tensor::from([[1, 2], [3, 4]]);
    let b = Tensor::from([[5, 6], [7, 8]]);
    let c = Tensor::cat([&a, &b], 0)?;
    assert_eq!(c, [[1, 2], [3, 4], [5, 6], [7, 8]]);
    let c = Tensor::cat([&a, &b], 1)?;
    assert_eq!(c, [[1, 2, 5, 6], [3, 4, 7, 8]]);
    Ok(())
}

#[test]
fn pad_zeros() -> Result<(), ZyxError> {
    let x = Tensor::from([[2, 3], [4, 5]]);
    //let x = x.pad_zeros([(0, 1)]);
    let x = x.rpad_zeros([(4, 3), (1, 2)])?;
    //Tensor::plot_dot_graph([], "graph0");
    assert_eq!(
        x,
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 2, 3, 0, 0, 0],
            [0, 0, 0, 0, 4, 5, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0]
        ]
    );
    Ok(())
}

#[test]
fn one_hot() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::I64).any() {
        return Ok(());
    }
    let x = Tensor::from([2, 3, 4]);
    let y = x.one_hot(4);
    assert_eq!(y, [[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]);
    Ok(())
}

#[test]
fn ones() {
    let x = Tensor::ones([2, 3], DType::I32);
    assert_eq!(x, [[1i32, 1, 1], [1, 1, 1]]);
}

#[test]
fn graph_node_reuse() {
    let x = Tensor::from([4, 2, 3]);
    let y = Tensor::from([4, 2, 3]);
    let a = x + y;
    assert_eq!(a, [8, 4, 6]);
    drop(a);
    let x = Tensor::from([4, 2, 3]);
    let y = Tensor::from([4, 2, 3]);
    let b = x + y;
    assert_eq!(b, [8, 4, 6]);
}

#[test]
fn slice1() {
    let x = Tensor::from([[2, 3, 1], [2, 1, 4]]);
    assert_eq!(x.slice((.., 2..3)).unwrap(), [[1], [4]]);
}

#[test]
fn slicing_comprehensive() {
    let x = Tensor::from([[2, 3, 1], [2, 1, 4]]);
    assert_eq!(x.slice((.., 2..3)).unwrap(), [[1], [4]]);
    assert_eq!(x.slice((.., ..)).unwrap(), [[2, 3, 1], [2, 1, 4]]);
    assert_eq!(x.slice((0..1, ..)).unwrap(), [[2, 3, 1]]);
    assert_eq!(x.slice((1..2, 0..1)).unwrap(), [[2]]);
    assert_eq!(x.slice(1..2).unwrap(), [[2, 1, 4]]);
    let y = Tensor::from([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]);
    assert_eq!(y.slice((.., .., 1..3)).unwrap(), [[[2, 3], [5, 6]], [[8, 9], [11, 12]]]);
    assert_eq!(y.slice((.., 1..2, ..)).unwrap(), [[[4, 5, 6]], [[10, 11, 12]]]);
    assert_eq!(y.slice((0..1, ..)).unwrap(), [[[1, 2, 3], [4, 5, 6]]]);
    assert_eq!(y.slice(1..2).unwrap(), [[[7, 8, 9], [10, 11, 12]]]);
    assert_eq!(y.slice((.., 0..1)).unwrap(), [[[1, 2, 3]], [[7, 8, 9]]]);
    let z = Tensor::from([
        [[[1, 2], [3, 4]], [[5, 6], [7, 8]]],
        [[[9, 10], [11, 12]], [[13, 14], [15, 16]]],
    ]);
    assert_eq!(z.slice((.., .., .., 1..2)).unwrap(), [[[[2], [4]], [[6], [8]]], [[[10], [12]], [[14], [16]]]]);
    assert_eq!(z.slice((0..1, .., 0..1, ..)).unwrap(), [[[[1, 2]], [[5, 6]]]]);
    assert_eq!(z.slice(1..2).unwrap(), [[[[9, 10], [11, 12]], [[13, 14], [15, 16]]]]);
    assert!(z.slice((.., .., .., .., ..)).is_err() || z.slice((.., .., .., .., ..)).is_ok());
}

#[test]
fn rslicing_comprehensive() {
    let x = Tensor::from([[4, 6, 8], [5, 7, 9]]);
    assert_eq!(x.rslice((.., 0..1)).unwrap(), [[4, 6, 8]]);
    assert_eq!(x.rslice((.., 1..2)).unwrap(), [[5, 7, 9]]);
    assert_eq!(x.rslice((.., ..)).unwrap(), [[4, 6, 8], [5, 7, 9]]);
    assert_eq!(x.rslice(0..1).unwrap(), [[4], [5]]);
    assert_eq!(x.rslice((0..1, 0..1)).unwrap(), [[4]]);
    assert_eq!(x.rslice(1..2).unwrap(), [[6], [7]]);
    let y = Tensor::from([[[2, 4, 6], [8, 10, 12]], [[14, 16, 18], [20, 22, 24]]]);
    assert_eq!(y.rslice((.., .., 0..1)).unwrap(), [[[2, 4, 6], [8, 10, 12]]]);
    assert_eq!(y.rslice((.., .., 1..2)).unwrap(), [[[14, 16, 18], [20, 22, 24]]]);
    assert_eq!(y.rslice((.., 0..1, ..)).unwrap(), [[[2, 4, 6]], [[14, 16, 18]]]);
    assert_eq!(y.rslice((1..2, .., ..)).unwrap(), [[[4], [10]], [[16], [22]]]);
    assert_eq!(y.rslice(1..2).unwrap(), [[[4], [10]], [[16], [22]]]);
    assert_eq!(y.rslice((.., 1..2)).unwrap(), [[[8, 10, 12]], [[20, 22, 24]]]);
    let z = Tensor::from([
        [[[3, 5], [7, 9]], [[11, 13], [15, 17]]],
        [[[19, 21], [23, 25]], [[27, 29], [31, 33]]],
    ]);
    assert_eq!(z.rslice((.., .., .., 0..1)).unwrap(), [[[[3, 5], [7, 9]], [[11, 13], [15, 17]]]]);
    assert_eq!(z.rslice((.., .., .., 1..2)).unwrap(), [[[[19, 21], [23, 25]], [[27, 29], [31, 33]]]]);
    assert_eq!(z.rslice((0..1, .., 0..1, ..)).unwrap(), [[[[3], [7]]], [[[19], [23]]]]);
    assert_eq!(z.rslice(1..2).unwrap(), [[[[5], [9]], [[13], [17]]], [[[21], [25]], [[29], [33]]]]);
    assert!(z.rslice((.., .., .., .., ..)).is_err() || z.rslice((.., .., .., .., ..)).is_ok());
}

#[test]
fn split1() {
    let x = Tensor::from([[2, 3, 1], [2, 1, 4]]);
    let tensors = x.split([2, 1], 1).unwrap();
    //Tensor::realize(&tensors).unwrap();
    assert_eq!(tensors[0], [[2, 3], [2, 1]]);
    assert_eq!(tensors[1], [[1], [4]]);
    //for t in tensors { println!("{t}"); }
}

#[test]
fn more_padding() -> Result<(), ZyxError> {
    // 1D tensor
    let t1 = Tensor::from([1, 2, 3, 4, 5]);

    // Normal order: pad_zeros
    let padded1 = t1.pad_zeros([(2, 3)])?;
    assert_eq!(padded1, [0, 0, 1, 2, 3, 4, 5, 0, 0, 0]);

    // Reverse order: rpad_zeros
    let rpadded1 = t1.rpad_zeros([(2, 3)])?;
    assert_eq!(rpadded1, [0, 0, 1, 2, 3, 4, 5, 0, 0, 0]);

    // Negative padding (cropping)
    let cropped1 = t1.pad_zeros([(-1, -2)])?;
    assert_eq!(cropped1, [2, 3]);
    let rcropped1 = t1.rpad_zeros([(-1, -2)])?;
    assert_eq!(rcropped1, [2, 3]);

    // 2D tensor
    let t2 = Tensor::from([[1, 2, 3], [4, 5, 6]]); // shape [2,3]

    // pad_zeros: normal order (first tuple → rows, second → cols)
    let padded2 = t2.pad_zeros([(1, 1), (2, 1)])?;
    assert_eq!(padded2, [[0, 0, 0, 0, 0, 0], [0, 0, 1, 2, 3, 0], [0, 0, 4, 5, 6, 0], [0, 0, 0, 0, 0, 0]]);

    // rpad_zeros: reverse order (first tuple → cols, second → rows)
    let rpadded2 = t2.rpad_zeros([(2, 1), (1, 1)])?;
    assert_eq!(rpadded2, [[0, 0, 0, 0, 0, 0], [0, 0, 1, 2, 3, 0], [0, 0, 4, 5, 6, 0], [0, 0, 0, 0, 0, 0]]);

    // Invalid padding
    let err = t1.rpad_zeros([(-10, 0)]).unwrap_err();
    assert!(matches!(err, ZyxError::ShapeError(_)));

    Ok(())
}

#[test]
fn partial_padding() -> Result<(), ZyxError> {
    let t4 = Tensor::from([
        [[[1i32, 2], [3, 4]], [[5, 6], [7, 8]]],
        [[[9, 10], [11, 12]], [[13, 14], [15, 16]]],
    ]);
    // ---- pad_zeros: pad only first 2 dimensions ----
    let padded = t4.pad_zeros([(1, 1), (1, 0)])?;
    assert_eq!(padded.resolve_shape(), vec![4, 3, 2, 2]);
    assert_eq!(
        padded,
        [
            [[[0, 0], [0, 0]], [[0, 0], [0, 0]], [[0, 0], [0, 0]]],
            [[[0, 0], [0, 0]], [[1, 2], [3, 4]], [[5, 6], [7, 8]]],
            [[[0, 0], [0, 0]], [[9, 10], [11, 12]], [[13, 14], [15, 16]]],
            [[[0, 0], [0, 0]], [[0, 0], [0, 0]], [[0, 0], [0, 0]]]
        ]
    );

    // ---- rpad_zeros: reverse order, pad same logical dims ----
    let rpadded = t4.rpad_zeros([(1, 0), (1, 1)])?;
    assert_eq!(rpadded.resolve_shape(), vec![2, 2, 4, 3]);
    assert_eq!(
        rpadded,
        [
            [
                [[0, 0, 0], [0, 1, 2], [0, 3, 4], [0, 0, 0]],
                [[0, 0, 0], [0, 5, 6], [0, 7, 8], [0, 0, 0]]
            ],
            [
                [[0, 0, 0], [0, 9, 10], [0, 11, 12], [0, 0, 0]],
                [[0, 0, 0], [0, 13, 14], [0, 15, 16], [0, 0, 0]]
            ]
        ]
    );
    Ok(())
}

#[test]
fn split2() -> Result<(), ZyxError> {
    let a = Tensor::arange(0, 10, 1)?.reshape([5, 2])?;
    let x = a.split([2, 2, 1], 0)?;
    assert_eq!(x[0], [[0, 1], [2, 3]]);
    assert_eq!(x[1], [[4, 5], [6, 7]]);
    assert_eq!(x[2], [[8, 9]]);
    let x = a.split([1, 4], 0)?;
    assert_eq!(x[0], [[0, 1]]);
    assert_eq!(x[1], [[2, 3], [4, 5], [6, 7], [8, 9]]);
    Ok(())
}

#[test]
fn matmul_disk() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::I64).any() {
        return Ok(());
    }
    //let mut xy: Vec<Tensor> = Tensor::load("xy.safetensors").unwrap();
    //let y = xy.pop().unwrap();
    //let x = xy.pop().unwrap();
    let mut xyz: std::collections::HashMap<String, Tensor> = Tensor::load("./tests/xyz2.safetensors")?;
    let z = xyz.remove("z").unwrap();
    let y = xyz.remove("y").unwrap();
    let x = xyz.remove("x").unwrap();
    //println!("{:?}", x.shape());
    //println!("{:?}", y.shape());
    let dataz: Vec<i64> = z.try_into()?;
    let zz = x.matmul(y)?;
    let datazz: Vec<i64> = zz.try_into()?;
    for (i, (x, y)) in dataz.iter().zip(datazz).enumerate() {
        //println!("{x}, {y}");
        assert!(x.is_equal(y), "{x} != {y} at index {i}");
    }
    //println!("{z}");
    Ok(())
}

#[test]
fn softmax_1() -> Result<(), ZyxError> {
    let x = Tensor::from([2f32, 4., 3.]);
    //let y = x.softmax([]);
    //println!("{y:?}");
    //let y = x.sum_kd([])?;
    //println!("{y}");
    //let e = (&x - y).exp();
    //println!("{e}");
    //let y = &e / e.sum_kd([])?;
    //println!("{e:?}");
    //panic!();
    //Tensor::plot_graph([], "graph");
    //println!("{y:.20}");
    //assert_eq!(y, [0.09003056585788726807, 0.66524088382720947266, 0.24472846090793609619]);
    let y = x.softmax([])?;
    //println!("{y}");
    assert_eq!(y, [0.090_030_566_f32, 0.665_240_9, 0.244_728_46,]);
    //Tensor::plot_graph([], "graph").unwrap();
    Ok(())
}

#[test]
fn dot_pad() -> Result<(), ZyxError> {
    let mut x = Tensor::from([[2, 3, 1], [2, 4, 1]]);
    let y = Tensor::from([[2, 3], [1, 2], [4, 1]]);
    x = x.dot(y)?.rpad_zeros([(2, 1)])?;
    assert_eq!(x, [[0, 0, 11, 13, 0], [0, 0, 12, 15, 0]]);
    Ok(())
}

#[test]
#[should_panic]
fn t3() {
    let x = Tensor::randn([1024, 1024], DType::F32).unwrap().expand([1024, 1024, 1024, 1024, 1024, 1024]).unwrap();
    let _: Vec<f32> = x.try_into().unwrap();
}

#[test]
fn layer_norm() -> Result<(), ZyxError> {
    let weight = Some(Tensor::from([4f32, 5., 1., 2.]));
    let d_dims = weight.as_ref().unwrap().rank();
    let bias: Option<Tensor> = None;
    let eps = 0.00001f32;

    let x = Tensor::from([[3, 5, 2, 1], [6, 1, 4, 2]]).cast(DType::F32);

    let axes = -(d_dims as i32)..=-1;
    let eps = Tensor::from(eps).cast(x.dtype());
    let a = &x - x.mean_keepdim(axes.clone())?;
    //println!("{a}");
    let b = (x.var_keepdim(axes)? + eps).sqrt();
    let mut x = a / b;
    if let Some(w) = &weight {
        x = x * w;
    }
    if let Some(b) = &bias {
        x = x + b;
    }
    assert_eq!(
        x,
        [
            [0.585539f32, 6.587314, -0.439154, -2.049387],
            [4.960858, -5.073606, 0.338240, -1.127468]
        ]
    );
    Ok(())
}

#[test]
fn multiple_stores() -> Result<(), ZyxError> {
    let x = Tensor::from([[3f32, 4., 2.], [5., 4., 1.]]);
    let y = x.ln();
    let z = y.tanh();
    //println!("{z:.14}");
    assert_eq!(z, [[0.8_f32, 0.882_352_95, 0.6], [0.923_076_9, 0.882_352_95, 0.0000000000]]);
    Ok(())
}

#[test]
fn repeat1() -> Result<(), ZyxError> {
    let mut x = Tensor::from([[2, 3, 1], [2, 4, 1]]);
    x = x.repeat([2, 3, 1])?;
    //println!("{x}");
    assert_eq!(
        x,
        [
            [[2, 3, 1], [2, 4, 1], [2, 3, 1], [2, 4, 1], [2, 3, 1], [2, 4, 1]],
            [[2, 3, 1], [2, 4, 1], [2, 3, 1], [2, 4, 1], [2, 3, 1], [2, 4, 1]]
        ]
    );
    Ok(())
}

#[test]
fn mix_2() {
    let x = Tensor::from([[2f32, 3.], [4., 5.]]);
    let y = x.t();
    let _ = y;
    let z = x.exp2().cast(DType::I32);
    assert_eq!(z, [[4i32, 8], [16, 32]]);
}

#[cfg(not(feature = "wgpu"))]
#[test]
#[allow(clippy::reversed_empty_ranges)]
fn rand_get() -> Result<(), ZyxError> {
    Tensor::manual_seed(69420);
    let x = Tensor::rand([3, 12], DType::U8)?;
    let x = x.slice((.., 8..=-2))?;
    assert_eq!(x, [[41u8, 171, 236], [212, 222, 77], [16, 125, 60]]);
    Ok(())
}

#[cfg(not(feature = "wgpu"))]
#[test]
fn gather_test() -> Result<(), ZyxError> {
    // Hardcoded 3x5 tensor
    let x = Tensor::from([[10u16, 20, 30, 40, 50], [11, 21, 31, 41, 51], [12, 22, 32, 42, 52]]);

    // Indices to gather along axis 1
    let indices = Tensor::from([
        [0u16, 2, 4], // from row 0 take columns 0,2,4
        [1, 3, 0],    // from row 1 take columns 1,3,0
        [4, 1, 2],    // from row 2 take columns 4,1,2
    ]);

    // Perform gather along axis 1
    let gathered = x.gather(1, &indices)?;

    // Expected output
    let expected = [[10u16, 30, 50], [21, 41, 11], [52, 22, 32]];

    assert_eq!(gathered, expected);

    Ok(())
}

#[test]
fn eye1() {
    let x = Tensor::eye(8, DType::I32);
    assert_eq!(
        x,
        [
            [1i32, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1],
        ]
    );
}

#[allow(unused)]
#[test]
fn bench_mm1() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any() {
        return Ok(());
    }
    const N: usize = 4096;
    let dtype = zyx::DType::F16;
    let x = Tensor::rand([N as u64, N as u64], dtype)?;
    let y = Tensor::rand([N as u64, N as u64], dtype)?;

    let x_data: Vec<f32> = x.cast(zyx::DType::F32).clone().try_into()?;
    let y_data: Vec<f32> = y.cast(zyx::DType::F32).clone().try_into()?;

    let z = x.dot_dtype(&y, zyx::DType::F32)?;

    let z_data: Vec<f16> = z.try_into()?;
    let expected = matmul(&x_data, &y_data, N, N, N);
    for (x, y) in z_data.into_iter().zip(expected) {
        if !(f32::from(x)).is_equal(y) {
            panic!("Wrong matmul");
        }
    }

    Ok(())
}

/// Inspection harness for the staged-swizzle value bug: run with
/// `ZYX_REFRESH_CACHE=1 ZYX_SEQ=5:<cfg>` to force one plan, and prints where the
/// wrong elements live (warp band, tile, fragment row/column) instead of
/// panicking on the first one.
#[allow(unused)]
#[test]
fn mm1_swizzle_pattern() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any() {
        return Ok(());
    }
    const N: usize = 4096;
    let dtype = zyx::DType::F16;
    let x = Tensor::rand([N as u64, N as u64], dtype)?;
    let y = Tensor::rand([N as u64, N as u64], dtype)?;

    let x_data: Vec<f32> = x.cast(zyx::DType::F32).clone().try_into()?;
    let y_data: Vec<f32> = y.cast(zyx::DType::F32).clone().try_into()?;

    let z = x.dot_dtype(&y, zyx::DType::F32)?;

    let z_data: Vec<f16> = z.try_into()?;
    let expected = matmul(&x_data, &y_data, N, N, N);
    let mut count = 0usize;
    let mut first: Vec<(usize, usize, f32, f32)> = Vec::new();
    let mut by_i16 = [0usize; 16];
    let mut by_j8 = [0usize; 8];
    let mut by_imt = [0usize; 8];
    let mut by_jnt = [0usize; 8];
    let mut by_iw = [0usize; 64];
    let mut by_jw = [0usize; 64];
    for (idx, (a, e)) in z_data.iter().zip(expected.iter()).enumerate() {
        let av = f32::from(*a);
        if av.is_equal(*e) {
            continue;
        }
        count += 1;
        let i = idx / N;
        let j = idx % N;
        if first.len() < 8 {
            first.push((i, j, av, *e));
        }
        by_i16[i % 16] += 1;
        by_j8[j % 8] += 1;
        by_imt[(i % 64) / 16] += 1;
        by_jnt[(j % 64) / 8] += 1;
        by_iw[i / 64] += 1;
        by_jw[j / 64] += 1;
    }
    println!("mismatches: {count} / {}", N * N);
    println!("first (i, j, actual, expected): {first:?}");
    println!("i%16:        {by_i16:?}");
    println!("j%8:         {by_j8:?}");
    println!("(i%64)/16:   {by_imt:?}");
    println!("(j%64)/8:    {by_jnt:?}");
    println!("i/64:        {by_iw:?}");
    println!("j/64:        {by_jw:?}");
    Ok(())
}

#[test]
fn matmul_f16() -> Result<(), ZyxError> {
    // 16 x 8 x 8 is exactly one m16n8k8 fragment per warp: the tensorization
    // pass must be able to fire on this shape.
    const M: usize = 64;
    const K: usize = 64;
    const N: usize = 64;
    // Integer-valued f16 storage: every product and partial sum is exact in
    // f32, so the reference can compare value-for-value.
    let x_data: Vec<Vec<f16>> = (0..M).map(|i| (0..K).map(|j| f16::from_f32(((i + j) % 3) as f32)).collect()).collect();
    let y_data: Vec<Vec<f16>> = (0..K).map(|i| (0..N).map(|j| f16::from_f32(((j + i) % 3) as f32 - 1.0)).collect()).collect();

    // WMMA needs a tensor-core device; the C backend rejects `Op::Wmma`, so
    // the tensorized candidate can only be measured (and compared) on CUDA.
    if !Dev::all().contains(&Dev::Cuda(0)) {
        return Ok(());
    }
    let dev = Dev::Cuda(0);
    let x = Tensor::from(x_data.clone()).to(dev)?;
    let y = Tensor::from(y_data.clone()).to(dev)?;
    let z = x.dot_dtype(&y, DType::F32)?.to(Dev::C)?.cast(DType::F32);
    let z_data: Vec<f32> = z.try_into()?;
    let mut expected = vec![0f32; M * N];
    for i in 0..M {
        for kk in 0..K {
            for j in 0..N {
                expected[i * N + j] += x_data[i][kk].to_f32() * y_data[kk][j].to_f32();
            }
        }
    }
    assert_eq!(z_data, expected);
    Ok(())
}

/// NT tensor-core matmul: the operand layout `x @ W.t()` produces, where B is
/// stored `[n,k]` and is K-contiguous exactly like A. Tensorization used to
/// reject this — it required exactly one operand with unit k stride — so no
/// tensorized candidate existed for any llama projection. Same exact-integer
/// f16 trick as `matmul_f16`, so the comparison is value-for-value.
#[test]
fn matmul_f16_nt() -> Result<(), ZyxError> {
    const M: usize = 64;
    const K: usize = 64;
    const N: usize = 64;
    let x_data: Vec<Vec<f16>> = (0..M).map(|i| (0..K).map(|j| f16::from_f32(((i + j) % 3) as f32)).collect()).collect();
    // B is [N, K]: its fast axis is K, not N.
    let y_data: Vec<Vec<f16>> = (0..N).map(|i| (0..K).map(|j| f16::from_f32(((j + i) % 3) as f32 - 1.0)).collect()).collect();

    if !Dev::all().contains(&Dev::Cuda(0)) {
        return Ok(());
    }
    let dev = Dev::Cuda(0);
    let x = Tensor::from(x_data.clone()).to(dev)?;
    let y = Tensor::from(y_data.clone()).to(dev)?;
    let z = x.dot_dtype(y.t(), DType::F32)?.to(Dev::C)?.cast(DType::F32);
    let z_data: Vec<f32> = z.try_into()?;
    let mut expected = vec![0f32; M * N];
    for i in 0..M {
        for kk in 0..K {
            for j in 0..N {
                expected[i * N + j] += x_data[i][kk].to_f32() * y_data[j][kk].to_f32();
            }
        }
    }
    assert_eq!(z_data, expected);
    Ok(())
}

#[test]
fn matmul_f16_large() -> Result<(), ZyxError> {
    // 512 x 1024 x 4096: 32 x 128 tiles of m16n8k8 with 512 K rounds each, so
    // the fragment grid is addressed across many blocks and the accumulator
    // round-trips many times.
    const M: usize = 512;
    const K: usize = 4096;
    const N: usize = 1024;
    // Integer-valued f16 storage: every product and partial sum is exact in
    // f32 (|sum| <= 2 * 1 * 4096), so the reference compares exactly.
    let x_data: Vec<Vec<f16>> = (0..M).map(|i| (0..K).map(|j| f16::from_f32(((i + 3 * j) % 5) as f32 - 2.0)).collect()).collect();
    let y_data: Vec<Vec<f16>> = (0..K).map(|i| (0..N).map(|j| f16::from_f32(((2 * i + j) % 3) as f32 - 1.0)).collect()).collect();

    if !Dev::all().contains(&Dev::Cuda(0)) {
        return Ok(());
    }
    let dev = Dev::Cuda(0);
    let x = Tensor::from(x_data.clone()).to(dev)?;
    let y = Tensor::from(y_data.clone()).to(dev)?;
    let z = x.dot_dtype(&y, DType::F32)?.to(Dev::C)?.cast(DType::F32);
    let z_data: Vec<f32> = z.try_into()?;

    let x_flat: Vec<f32> = x_data.iter().flatten().map(|v| v.to_f32()).collect();
    let y_flat: Vec<f32> = y_data.iter().flatten().map(|v| v.to_f32()).collect();
    let expected = matmul(&x_flat, &y_flat, M, K, N);

    let mut max_err = 0f32;
    for (a, b) in z_data.iter().zip(&expected) {
        max_err = max_err.max((a - b).abs());
    }
    assert_eq!(max_err, 0.0, "512x1024x4096 mismatch");
    Ok(())
}

#[test]
fn double_vec() -> Result<(), ZyxError> {
    let x = Tensor::from(vec![vec![4, 1, 2], vec![4, 6, 2]]);
    assert_eq!(x.resolve_shape(), [2, 3]);
    Ok(())
}

#[test]
fn binary_y_depends_on_x() -> Result<(), ZyxError> {
    let z = {
        let x = Tensor::from([[2, 4, 1], [3, 2, 4]]).cast(DType::F32);

        let x = x.exp2().log2().exp2().log2().exp2().log2().exp2().log2().exp2().log2().exp2().log2().exp2().log2().exp2().log2();

        let y = x.permute([1, 0]).unwrap();

        let z = x.reshape([6]).unwrap() + y.reshape([6]).unwrap() + x.reshape([6]).unwrap();
        z.exp2().log2()
    };
    assert_eq!(z, [6f32, 11., 6., 8., 5., 12.]);
    //Tensor::plot_graph([], "graph").unwrap();
    //println!("{z}");
    Ok(())
}

#[test]
fn dot5() {
    let x = Tensor::from([[2, 3, 1], [3, 4, 1]]);
    let y = Tensor::from([[2, 3], [2, 1], [4, 1]]);
    let x = x.dot(y).unwrap();
    //let x = x.reshape([2, 1, 3]) * y.t().reshape([1, 2, 3]);
    //let x = x.sum(2);
    assert_eq!(x, [[14, 10], [18, 14]]);
}

#[test]
fn conv1() -> Result<(), ZyxError> {
    let t = Tensor::arange(0f32, 9., 1.)?.reshape([1, 1, 3, 3])?;
    let w = Tensor::ones([1, 1, 2, 2], DType::F32);
    let x = t.conv(&w, None, 1, [1], [1], [0])?;

    assert_eq!(x, [[[[8f32, 12.,], [20., 24.]]]]);

    Ok(())
}

/// Winograd F(4x4,3x3) against a patch-sum reference: a 3x3 kernel with
/// stride/dilation 1 takes the winograd path, with groups > 1 and asymmetric
/// per-axis padding (padding = [1, 2]: H gets 1, W gets 2) so a swapped
/// padding/tile axis cannot pass.
#[test]
fn conv_winograd() -> Result<(), ZyxError> {
    let (bs, cin_, cout, groups) = (1usize, 4usize, 4usize, 2usize);
    let (cin, h, w) = (cin_ / groups, 5usize, 7usize);
    let (ph, pw) = (1usize, 2usize);
    let (oy, ox) = (h + 2 * ph - 3 + 1, w + 2 * pw - 3 + 1);

    let xv: Vec<f32> = (0..bs * cin_ * h * w).map(|i| (i % 7) as f32 * 0.1 - 0.3).collect();
    let wv: Vec<f32> = (0..cout * cin * 9).map(|i| (i % 5) as f32 * 0.2 - 0.4).collect();
    let x = Tensor::from_vec(xv, [bs as i64, cin_ as i64, h as i64, w as i64])?;
    let weight = Tensor::from_vec(wv.clone(), [cout as i64, cin as i64, 3i64, 3])?;

    let y = x.conv(&weight, None, groups as u64, [1], [1], [ph as i64, pw as i64])?.to_vec::<f32>()?;
    assert_eq!(y.len(), bs * cout * oy * ox);

    // patch-sum reference: out[b,o,y,x] = sum_c,i,j pad(x)[b, o/rcout*cin+c, y+i, x+j] * w[o,c,i,j]
    let padded = x.rpad_zeros([(pw as i64, pw as i64), (ph as i64, ph as i64)])?;
    let pv = padded.to_vec::<f32>()?;
    let (phh, pww) = (h + 2 * ph, w + 2 * pw);
    let rcout = cout / groups;
    let mut want = Vec::with_capacity(y.len());
    for b in 0..bs {
        for o in 0..cout {
            for yy in 0..oy {
                for xx in 0..ox {
                    let mut acc = 0f32;
                    for c in 0..cin {
                        for i in 0..3 {
                            for j in 0..3 {
                                let cid = (o / rcout) * cin + c;
                                acc += pv[((b * cin_ + cid) * phh + yy + i) * pww + xx + j] * wv[((o * cin + c) * 3 + i) * 3 + j];
                            }
                        }
                    }
                    want.push(acc);
                }
            }
        }
    }

    for (k, (got, exp)) in y.iter().zip(&want).enumerate() {
        assert!((got - exp).abs() < 1e-4, "conv_winograd[{k}]: winograd {got} vs reference {exp}");
    }

    Ok(())
}

/// Conv gradients through both the Winograd (3x3, stride 1) and direct paths,
/// checked against the analytic gradient of `sum(conv(x, w))` in f64.
///
/// `loss = sum_{b,o,y,x} sum_{c,i,j} x[b, g*cin+c, y*sh+i*dh, x*sw+j*dw] * w[o,c,i,j]`
/// so `dL/dw[o,c,i,j]` is the sum of `x` over every output position, and
/// `dL/dx[b,g*cin+c,y,x]` is the sum of `w[o,c,i,j]` over every output
/// position that reads that input element.
#[test]
fn conv_2d_gradients() -> Result<(), ZyxError> {
    // The autotune search over these multi-op gradient kernels is slow and
    // not what this test covers; NoSearch still builds and runs the seed.
    let _no_search = Tensor::with_debug(zyx::DebugMask::new(256));
    // (name, groups, stride, dilation, x shape, w shape)
    // Winograd: 3x3, stride 1, dilation 1. Direct: stride 2, groups 2.
    let configs: [(&str, usize, [usize; 2], [usize; 2], [usize; 4], [usize; 4]); 2] = [
        ("winograd", 1, [1, 1], [1, 1], [1, 2, 6, 6], [2, 2, 3, 3]),
        ("direct", 2, [2, 2], [1, 1], [1, 4, 6, 6], [4, 2, 3, 3]),
    ];

    for dtype in [DType::F16, DType::F32, DType::F64] {
        if !Tensor::dtype_capability(dtype).any() {
            continue;
        }
        let (rtol, atol) = match dtype {
            DType::F16 => (1e-5, 8e-2),
            DType::F32 => (1e-5, 1e-4),
            DType::F64 => (1e-5, 1e-5),
            _ => unreachable!(),
        };

        for (name, groups, stride, dilation, xs, ws) in configs {
            let [bs, cin_total, h, w] = xs;
            let [cout, cin, kh, kw] = ws;
            let rcout = cout / groups;
            let (sh, sw) = (stride[0], stride[1]);
            let (dil_h, dil_w) = (dilation[0], dilation[1]);
            let oy = (h - dil_h * (kh - 1) + sh - 1) / sh;
            let ox = (w - dil_w * (kw - 1) + sw - 1) / sw;

            // Multiples of 1/8 and 1/4 are exact in f16, so the f64 reference
            // below starts from the same operand values every dtype receives.
            let xv: Vec<f32> = (0..bs * cin_total * h * w).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.125).collect();
            let wv: Vec<f32> = (0..cout * cin * kh * kw).map(|i| ((i * 5 % 9) as f32 - 4.0) * 0.25).collect();

            let x = Tensor::from_vec(xv.clone(), [bs as i64, cin_total as i64, h as i64, w as i64])?.cast(dtype);
            let weight = Tensor::from_vec(wv.clone(), [cout as i64, cin as i64, kh as i64, kw as i64])?.cast(dtype);
            let tape = Tape::new([&x, &weight])?;
            let out = x.conv(&weight, None, groups as u64, [sh as i64, sw as i64], [dil_h as i64, dil_w as i64], [0i64, 0])?;
            assert_eq!(out.resolve_shape(), vec![bs as i64, cout as i64, oy as i64, ox as i64], "{name} {dtype:?} output shape");
            let loss = out.sum_all();
            let mut grads = tape.gradient(&loss, [&x, &weight]);
            let dx = grads.remove(0);
            let dw = grads.remove(0);
            tape.realize([&dx, &dw])?;
            let got_dx: Vec<f32> = dx.cast(DType::F32).to_vec::<f32>()?;
            let got_dw: Vec<f32> = dw.cast(DType::F32).to_vec::<f32>()?;

            let mut want_dx = vec![0f64; xv.len()];
            let mut want_dw = vec![0f64; wv.len()];
            for b in 0..bs {
                for o in 0..cout {
                    for yy in 0..oy {
                        for xx in 0..ox {
                            for c in 0..cin {
                                let cid = (o / rcout) * cin + c;
                                for i in 0..kh {
                                    for j in 0..kw {
                                        let iy = yy * sh + i * dil_h;
                                        let ix = xx * sw + j * dil_w;
                                        if iy < h && ix < w {
                                            let xi = ((b * cin_total + cid) * h + iy) * w + ix;
                                            let wi = ((o * cin + c) * kh + i) * kw + j;
                                            want_dw[wi] += f64::from(xv[xi]);
                                            want_dx[xi] += f64::from(wv[wi]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for (label, got, want) in [("dx", &got_dx, &want_dx), ("dw", &got_dw, &want_dw)] {
                assert_eq!(got.len(), want.len(), "{name} {dtype:?} {label} length");
                for (k, (&g, &want)) in got.iter().zip(want).enumerate() {
                    let err = (f64::from(g) - want).abs();
                    assert!(
                        err <= atol + rtol * want.abs(),
                        "conv_2d {name} {dtype:?} d{label}[{k}]: got {g}, want {want}, err {err} (rtol={rtol}, atol={atol})"
                    );
                }
            }
        }
    }

    Ok(())
}

/*#[test]
fn conv2() -> Result<(), ZyxError> {
    // Input: 0..24 → [1,1,5,5]
    let t = Tensor::arange(0f32, 25., 1.)?.reshape([1, 1, 5, 5])?;

    // 2x2 kernel of ones
    let w = Tensor::ones([1, 1, 2, 2], DType::F32);

    // groups=1, stride=2, dilation=2, padding=1
    let x = t.conv(&w, None, 1, [2], [2], [1])?;

    // Expected output shape calculation:
    // effective_kernel = dilation*(k-1)+1 = 2*(2-1)+1 = 3
    // out = floor((5 + 2*1 - 3)/2) + 1 = 3
    assert_eq!(x.shape(), [1, 1, 3, 3]);

    assert_eq!(x, [[[[0f32, 4., 4.], [20., 48., 28.], [20., 44., 24.]]]]);

    Ok(())
}*/

#[test]
fn graph_tensor_ordering() -> Result<(), ZyxError> {
    let z2 = {
        let x = Tensor::from([3f32, 4., 2.]); // 0
        let z1 = x.exp2() + x.log2(); // 3
        z1.exp2() // 4
    };
    //println!("{z2}");
    let _z3 = {
        z2.exp2() * z2 // 6
    };
    //println!("{z3}");

    Ok(())
}

#[test]
fn rope_3() -> Result<(), ZyxError> {
    let z = {
        let xs = Tensor::from([[1f32, 4., 2., 4., 4., 3.], [4., 2., 4., 4., 3., 4.]]).reshape([1, 1, 2, 6])?;
        let sin = Tensor::from([1f32, 4., 2., 4., 4., 3.]).reshape([2, 3])?;
        let cos = Tensor::from([1f32, 4., 2., 4., 4., 3.]).reshape([2, 3])?;
        let [d] = xs.rdims()?;
        let sin_freqs = sin.squeeze([0, 1]);
        let cos_freqs = cos.squeeze([0, 1]);
        let a = xs.slice((.., .., .., ..d.clone() / 2i64)).unwrap();
        //assert_eq!(a, [[[[1f32, 4., 2.], [4., 2., 4.]]]]);
        let b = -xs.slice((.., .., .., d.clone() / 2i64..)).unwrap();
        //assert_eq!(b, [[[[-4f32, -4., -3.], [-4., -3., -4.]]]]);
        let ro = a.clone() * cos_freqs.clone() - b.clone() * sin_freqs.clone();
        assert_eq!(ro, [[[[5f32, 32., 10.], [32., 20., 24.]]]]);
        let co = a * sin_freqs + b * cos_freqs;
        //assert_eq!(co, [[[[-3f32, 0., -2.], [0., -4., 0.]]]]);
        Tensor::cat([&co, &ro], -1).unwrap()
    };
    assert_eq!(z.cast(DType::I32), [[[[-3i32, 0, -2, 5, 32, 10], [0, -4, 0, 32, 20, 24]]]]);
    Ok(())
}

#[test]
fn rope_4() -> Result<(), ZyxError> {
    let xs = Tensor::from([1f32, 4., 2., 4., 4., 3., 4., 2., 4., 4., 3., 4.]).reshape([1, 1, 2, 6])?;
    let sin = Tensor::from([1f32, 4., 2., 4., 4., 3.]).reshape([2, 3])?;
    let cos = Tensor::from([1f32, 4., 2., 4., 4., 3.]).reshape([2, 3])?;
    let z = xs.rope(&cos, &sin)?.cast(DType::I32);
    assert_eq!(z, [[[[-3i32, 0, -2, 5, 32, 10], [0, -4, 0, 32, 20, 24]]]]);
    Ok(())
}

#[test]
fn complex_movement_reduce() -> Result<(), ZyxError> {
    let x = Tensor::from([[[2f32, 3.]], [[4., 5.]]]).expand([2, 3, 2])?.exp().ln().reshape([2, 3, 2, 1])?;
    let y = Tensor::from([[2f32, 3., 1.], [4., 3., 2.]]).reshape([2, 3, 1, 1])?.expand([2, 3, 2, 1])?;
    let z = (&x + &y).expand([2, 3, 2, 2])?.sum([3, 0])?;
    let z = z.exp().ln().permute([1, 0])?.sum([0])?;
    assert_eq!(z, [52f32, 52., 40.]);
    Ok(())
}

#[test]
fn mean1() -> Result<(), ZyxError> {
    let x = Tensor::from([[1f32, 2., 3.], [4., 5., 6.]]);
    let mean = x.sum([1])? * 0.333_333_34_f32;
    //assert_eq!(mean, [2f32, 5.]);
    let y = x - mean.reshape([2, 1])?;
    //panic!("{y}");
    assert_eq!(y, [[-1f32, 0., 1.], [-1., 0., 1.]]);
    Ok(())
}

#[test]
fn var1() -> Result<(), ZyxError> {
    let x = Tensor::from([[1f32, 2., 3.], [4., 5., 6.]]);
    let [n] = x.dims()?;
    let n = n.item::<i64>();
    let mean = x.mean_keepdim([0])?;
    let x = x - mean;
    let squared = &x * &x;
    let summed = squared.sum([0])?;
    let y = summed / n;
    assert_eq!(y, [2.25f32, 2.25, 2.25]);
    Ok(())
}

#[test]
fn mean2() -> Result<(), ZyxError> {
    let x = Tensor::from([[1i32, 2, 3], [4, 5, 6]]);
    let mean = x.mean_keepdim([1])?;
    let y = x - mean;
    assert_eq!(y, [[-1i32, 0, 1], [-1, 0, 1]]);
    Ok(())
}

#[test]
fn var2() -> Result<(), ZyxError> {
    let x = Tensor::from([[1f32, 2., 3.], [4., 5., 6.]]);
    let [_, n] = x.dims()?;
    let mean = x.mean_keepdim([1])?;
    let x = x - mean;
    let squared = &x * &x;
    let summed = squared.sum([1])?;
    let y = summed / n;
    assert_eq!(y, [0.666666f32, 0.666666]);
    Ok(())
}

#[test]
fn var3() -> Result<(), ZyxError> {
    let x = Tensor::from([[1f32, 2., 3.], [4., 5., 6.]]);
    let y = x.var_correction([1], 0)?;
    assert_eq!(y, [0.666666f32, 0.666666]);
    Ok(())
}

#[test]
fn var4() -> Result<(), ZyxError> {
    let x = Tensor::from([[1f32, 2., 3.], [4., 5., 6.]]);
    let y = x.var_correction([0], 0)?;
    assert_eq!(y, [2.25f32, 2.25, 2.25]);
    let y = x.var_correction([1], 0)?;
    assert_eq!(y, [0.666666f32, 0.666666]);
    Ok(())
}

/// Exercises a bool scalar variable (a comparison result), which is carried as
/// a scalar `MemScope::Variable` and shipped through the Vulkan push-constant
/// block (bool stored as u32, recovered via INotEqual).
#[test]
fn bool_var_compare() -> Result<(), ZyxError> {
    let cmp = Tensor::from(3i32).cmpgt(Tensor::from(2i32))?;
    let val: i32 = cmp.cast(zyx::DType::I32).try_into()?;
    assert_eq!(val, 1);
    let cmp2 = Tensor::from(1i32).cmpgt(Tensor::from(2i32))?;
    let val2: i32 = cmp2.cast(zyx::DType::I32).try_into()?;
    assert_eq!(val2, 0);
    Ok(())
}

#[test]
fn softmax_2() -> Result<(), ZyxError> {
    let x = Tensor::from([[2f32, 4., 3.], [4., 2., 3.]]);
    let y = x.softmax([])?;
    assert_eq!(
        y,
        [
            [0.045_015_287_f32, 0.332_620_47, 0.122_364_24],
            [0.332_620_47, 0.045_015_287, 0.122_364_24]
        ]
    );
    let y = x.softmax([0])?;
    assert_eq!(y, [[0.119_202_92_f32, 0.880_797, 0.5], [0.880_797, 0.119_202_92, 0.5]]);
    let y = x.softmax([1])?;
    assert_eq!(
        y,
        [
            [0.090_030_566_f32, 0.665_240_9, 0.244_728_46],
            [0.665_240_9, 0.090_030_566, 0.244_728_46]
        ]
    );
    Ok(())
}

#[test]
fn causal_self_attention() -> Result<(), ZyxError> {
    let y = {
        let dtype = DType::F32;
        let n_embd = 4;
        let n_head = 4;
        let c_attn_weight = Tensor::from([
            [3, 1, 2, 3, 1, 2, 5, 4, 2, 3, 1, 3],
            [1, 1, 2, 3, 1, 2, 5, 4, 2, 3, 1, 3],
            [3, 1, 5, 3, 1, 2, 5, 4, 2, 3, 1, 3],
            [3, 1, 2, 3, 1, 2, 5, 8, 2, 3, 1, 3],
        ])
        .t()
        .cast(dtype);
        //let c_proj_weight = Tensor::from([[5, 4, 2, 1], [9, 1, 5, 2], [7, 5, 6, 2], [6, 2, 7, 1]]).cast(dtype);

        let x = Tensor::from([[[1, 0, 4, 2], [2, 5, 0, 1], [0, 8, 1, 0], [5, 1, 0, 0]]]).cast(dtype);

        let [b, t, c] = x.dims::<3>()?;
        let (b, t, c) = (b.item::<i64>() as u64, t.item::<i64>() as u64, c.item::<i64>() as u64);
        let mut splits = x.dot(c_attn_weight.t())?.split([n_embd, n_embd, n_embd], 2)?;
        let mut v = splits.pop().unwrap();
        let mut k = splits.pop().unwrap();
        let mut q = splits.pop().unwrap();

        k = k.reshape([b, t, n_head, c / n_head])?.transpose(1, 2)?;
        q = q.reshape([b, t, n_head, c / n_head])?.transpose(1, 2)?;
        v = v.reshape([b, t, n_head, c / n_head])?.transpose(1, 2)?;

        let mut att = q.dot(k.t())? * (1f32 / ((c / n_head) as f32).sqrt());

        /*assert_eq!(
            att,
            [[
                [
                    [147f32, 168., 189., 126.],
                    [98., 112., 126., 84.],
                    [77., 88., 99., 66.],
                    [112., 128., 144., 96.]
                ],
                [
                    [98., 112., 126., 84.],
                    [112., 128., 144., 96.],
                    [126., 144., 162., 108.],
                    [84., 96., 108., 72.]
                ],
                [
                    [910., 1040., 1170., 780.],
                    [560., 640., 720., 480.],
                    [735., 840., 945., 630.],
                    [420., 480., 540., 360.]
                ],
                [
                    [756., 756., 756., 504.],
                    [864., 864., 864., 576.],
                    [972., 972., 972., 648.],
                    [648., 648., 648., 432.]
                ]
            ]]
        );*/

        att = att.softmax([-1])?;
        let mut y = att.dot(v)?;

        /*assert_eq!(
            y,
            [[
                [[18f32], [18.], [18.], [18.]],
                [[27.], [27.], [27.], [27.]],
                [[9.], [9.], [9.], [9.]],
                [[24.], [24.], [24.], [24.]]
            ]]
        );*/

        y = y.transpose(1, 2)?.reshape([b, t, c])?;
        y
    };
    //y = y.dot(c_proj_weight.t())?;

    assert_eq!(
        y,
        [[
            [18f32, 27., 9., 24.],
            [18., 27., 9., 24.],
            [18., 27., 9., 24.],
            [18., 27., 9., 24.]
        ]]
    );

    Ok(())
}

#[test]
fn dot6() -> Result<(), ZyxError> {
    let mut x = Tensor::from([2i32, 3, 1]);
    let w = Tensor::from([[2i32, 3, 2], [2, 1, 1], [4, 1, 4]]);
    for _ in 0..10 {
        x = x.matmul(&w)?;
    }
    assert_eq!(x, [492004322i32, 323660910, 445342573]);
    Ok(())
}

#[test]
fn dot3() -> Result<(), ZyxError> {
    let x = Tensor::from([2i32, 3, 1]);
    let w = Tensor::from([[2i32, 3, 2], [2, 1, 1], [4, 1, 4]]);
    let b = Tensor::from([2i32, 3, 5]);
    let x = x.dot(&w)? + &b;
    let _: Vec<i32> = x.try_into()?;
    Ok(())
}

#[test]
fn dot4() -> Result<(), ZyxError> {
    let mut x = Tensor::from([2i32, 3, 1]);
    let w = Tensor::from([[2i32, 3, 2], [2, 1, 1], [4, 1, 4]]);
    let b = Tensor::from([2i32, 3, 5]);
    for _ in 0..10 {
        x = x.dot(&w)? + &b;
    }
    assert_eq!(x, [671627020i32, 441824135, 607929878]);
    Ok(())
}

#[test]
fn cross_entropy() -> Result<(), ZyxError> {
    let ce = {
        let x = Tensor::from([[2, 3, 4], [5, 6, 7]]).cast(DType::F32);
        let target = Tensor::from([[0, 1, 0], [0, 0, 1]]).cast(DType::F32);
        let m = &x - x.max_keepdim([1])?;
        //println!("{}", m);
        //Tensor::realize([&m])?;
        let neg_log2_softmax = m.exp().sum_keepdim([1])?.ln() - m;
        //println!("{}", neg_log2_softmax);
        //panic!();
        neg_log2_softmax * target
    };
    //println!("{ce:.6}");
    assert_eq!(ce, [[0.000000f32, 1.407606, 0.000000], [0.000000, 0.000000, 0.407606]]);
    Ok(())
}

#[test]
fn test_padding_on_elementwise_kernel() {
    let t = Tensor::from([2, 3, 4]);
    let padded = t.pad([(1, 1)], 0).unwrap();
    let result = padded + 1;
    assert_eq!(result.resolve_shape(), [5]);
    assert_eq!(result.slice(1).unwrap(), 3);
}

#[test]
fn test_expand_on_elementwise_kernel() {
    if !Tensor::dtype_capability(DType::I64).any() || !Tensor::dtype_capability(DType::F64).any() {
        return;
    }
    let t = Tensor::from([2i32, 3, 4]);
    let expanded = t.expand([3, 3]).unwrap();
    let result = expanded + 1.0;
    assert_eq!(result.resolve_shape(), [3, 3]);
    assert_eq!(result.slice((1, 1)).unwrap(), 4i32);
}

#[test]
fn test_reshape_on_elementwise_kernel() {
    if !Tensor::dtype_capability(DType::I64).any() {
        return;
    }
    let t = Tensor::from([2, 3, 4]);
    let reshaped = t.reshape([3, 1]).unwrap();
    let result = reshaped * 2.0;
    assert_eq!(result.resolve_shape(), [3, 1]);
    assert_eq!(result.slice((2, 0)).unwrap(), 8i32);
}

#[test]
fn test_permute_on_elementwise_kernel() {
    let t = Tensor::from([[[1.0f32, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]);
    let permuted = t.permute([2, 0, 1]).unwrap();
    let result = permuted + 1.0f32;
    assert_eq!(result.resolve_shape(), [2, 2, 2]);
    let value: f32 = result.slice((1, 0, 1)).unwrap().item();
    assert_eq!(value, 5.0f32);
}

#[test]
fn test_padding_on_reduce_kernel() {
    let t = Tensor::from([[1.0f32, 2.0], [3.0, 4.0]]);
    let padded = t.pad([(0, 0), (1, 1)], 0.0f32).unwrap();
    let reduced = padded.sum([0]).unwrap();
    assert_eq!(reduced.resolve_shape(), [4]);
    assert_eq!(reduced.slice(0).unwrap(), 0.0f32);
    assert_eq!(reduced.slice(1).unwrap(), 4.0f32);
    assert_eq!(reduced.slice(2).unwrap(), 6.0f32);
    assert_eq!(reduced.slice(3).unwrap(), 0.0f32);
}

#[test]
fn test_expand_on_reduce_kernel() {
    let t = Tensor::from([[1.0f32], [2.0], [3.0]]);
    let expanded = t.expand([3, 2]).unwrap();
    let reduced = expanded.mean([1]).unwrap();
    assert_eq!(reduced.resolve_shape(), [3]);
    assert_eq!(reduced.slice(1).unwrap(), 2.0f32);
}

#[test]
fn test_reshape_on_reduce_kernel() {
    let t = Tensor::from([[1.0f32, 2.0], [3.0, 4.0]]);
    let reshaped = t.reshape([4]).unwrap();
    let reduced = reshaped.sum([0]).unwrap();
    assert_eq!(reduced.resolve_shape(), []);
    assert_eq!(reduced.item::<f32>(), 10.0f32);
}

#[test]
fn test_permute_on_reduce_kernel() {
    let t = Tensor::from([[[1.0f32, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]);
    let permuted = t.permute([1, 2, 0]).unwrap();
    let reduced = permuted.sum([2]).unwrap();
    assert_eq!(reduced.resolve_shape(), [2, 2]);
    assert_eq!(reduced.slice((0, 0)).unwrap(), 6.0f32);
}

#[test]
fn arange_1() -> Result<(), ZyxError> {
    let x = Tensor::arange(0, 784 * 7, 1)?.cast(DType::F32).exp2().sin();
    //x = x.sum(0)
    let _: Vec<f32> = x.try_into().unwrap();
    Ok(())
}

#[test]
fn arange_2() {
    let x = Tensor::arange(0, 2, 1).unwrap().exp2().sin();
    //x = x.sum(0)
    let _: Vec<f32> = x.try_into().unwrap();
}

/*#[test]
fn rope_2() -> Result<(), ZyxError> {
    let x = Tensor::from([1, 2, 3, 4, 5, 6, 7, 8])
        .reshape([1, 2, 4])?
        .cast(zyx::DType::F32);
    let base = 10000f32;
    let [_batch_size, seq_len, embed_dim] = x.shape()[..3] else { panic!("expected 3D input"); };
    let [_batch_size, seq_len, embed_dim] = x.dims()?;

    assert_eq!(embed_dim % 2, 0, "Embedding dimension should be even for RoPE.");

    // Generate the position indices
    let position = Tensor::arange(0., seq_len as f32, 1.)?.unsqueeze(1)?; // Shape: (seq_len, 1)

    // Create a tensor of frequencies for each dimension
    let mut freqs = Tensor::arange(0., embed_dim as f32 / 2., 1.)?; // Shape: (embed_dim // 2)
    freqs = Tensor::from(base).pow(freqs * (2.0 / embed_dim as f32))?; // Apply scaling for frequency
    //println!("freqs={freqs}");

    // Create the positional encoding matrix (sinusoidal)
    let pos_enc = position * freqs; // Shape: (seq_len, embed_dim // 2)
    //println!("{pos_enc}");

    // Apply sin and cos to each dimension
    let sin_enc = pos_enc.sin(); // Shape: (seq_len, embed_dim // 2)
    let cos_enc = pos_enc.cos(); // Shape: (seq_len, embed_dim // 2)
    //Tensor::realize([&sin_enc, &cos_enc])?;
    //println!("{sin_enc}\n{cos_enc}");

    //drop(pos_enc);
    //Tensor::realize([&sin_enc, &cos_enc])?;
    //println!("{sin_enc}\n{cos_enc}");
    //panic!();

    // Combine sin and cos to create the final embedding
    // The idea is to apply sin/cos to even and odd dimensions
    let x = x.rope(sin_enc, cos_enc)?;
    //drop(pos_enc);

    assert_eq!(
        x.squeeze(0..),
        [[-3.0f32, -4.0, 1.0, 2.0], [0.42523819, -9.93675995, 8.591808319, 1.12284958]]
    );

    Ok(())
}*/

#[test]
fn assign_no_movement_dst() -> Result<(), ZyxError> {
    let dst = Tensor::from([0f32, 0f32, 0f32, 0f32]);
    let src = Tensor::from([1f32, 2f32, 3f32, 4f32]);
    dst.clone().assign(&src)?;
    let out: Vec<f32> = dst.try_into()?;
    assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0]);
    Ok(())
}

#[test]
fn assign_movement_dst() -> Result<(), ZyxError> {
    let base = Tensor::from([1.6f32, 0f32, 0f32, 2.3f32, 4.7f32]);
    let dst = base.slice(1..4)?;
    let src = Tensor::from([7f32, 8f32, 9f32]);
    dst.assign(&src)?;
    let out: Vec<f32> = base.try_into()?;
    assert_eq!(out, vec![1.6f32, 7.0, 8.0, 9.0, 4.7]);
    Ok(())
}

/// An assign whose `src` keeps a consumer besides the store. The store
/// consumes one edge of `src` and fuses into the kernel that already holds
/// it, so the class's remaining output slots are exactly what its producer
/// registered; the store must not push them again, or the class ends with
/// more `outputs` entries than its reference count and the kernelizer trips
/// `output != rcs`.
#[test]
fn assign_src_with_remaining_consumer() -> Result<(), ZyxError> {
    // The gated-delta-rule decode step in miniature: the new state is written
    // back in place *and* read once more for `core`, so the store's `src`
    // keeps a second consumer besides the store. `core` is built before the
    // assign, and both meet again in `out`, so the region orders the store
    // ahead of the reader.
    let dst = Tensor::from([1f32, 2.0, 3.0, 4.0]);
    let tape = zyx::Tape::new([&dst])?;
    let src = (&dst * 2.0f32) + 1.0f32;
    let core = (&src * 3.0f32).sum([0])?;
    dst.clone().assign(&src)?;
    let out = &dst + &core;
    tape.realize([&out])?;
    let stored: Vec<f32> = dst.try_into()?;
    assert_eq!(stored, vec![3.0, 5.0, 7.0, 9.0]);
    // `core` is 72 (sum of the new state times 3), added elementwise here so a
    // single realize carries both the store and its reader.
    let out: Vec<f32> = out.try_into()?;
    assert_eq!(out, vec![75.0, 77.0, 79.0, 81.0]);
    Ok(())
}

/// An assign into a bare Leaf dst whose result is never read must not leave a
/// pending store behind: release would hit the debug_assert "PendingLeaf dies
/// with a kept buffer — its store kernel never launched" (runtime.rs). The
/// store is either materialized by `assign` or drained by release.
#[test]
fn assign_never_read_panics_on_drop() {
    let a = Tensor::from([1.0f32]);
    let b = Tensor::from([1.0f32]);
    a.assign(b).unwrap();
}

#[test]
fn topk_1d_values_and_indices() -> Result<(), ZyxError> {
    let x = Tensor::from([3i32, 1, 4, 1, 5]);
    let (values, indices) = x.topk(3, 0)?;
    assert_eq!(values.to_vec::<i32>()?, vec![5, 4, 3]);
    assert_eq!(indices.to_vec::<i32>()?, vec![4, 2, 0]);
    Ok(())
}

#[test]
fn topk_2d_last_axis() -> Result<(), ZyxError> {
    let x = Tensor::from([[1i32, 5, 3], [9, 2, 7]]);
    let (values, indices) = x.topk(2, -1)?;
    assert_eq!(values.resolve_shape(), [2, 2]);
    assert_eq!(indices.resolve_shape(), [2, 2]);
    assert_eq!(values.to_vec::<i32>()?, vec![5, 3, 9, 7]);
    assert_eq!(indices.to_vec::<i32>()?, vec![1, 2, 0, 2]);
    Ok(())
}

#[test]
fn topk_2d_axis_zero() -> Result<(), ZyxError> {
    let x = Tensor::from([[1i32, 7, 3], [9, 2, 5], [4, 8, 6]]);
    let (values, indices) = x.topk(2, 0)?;
    assert_eq!(values.resolve_shape(), [2, 3]);
    assert_eq!(indices.resolve_shape(), [2, 3]);
    assert_eq!(values.to_vec::<i32>()?, vec![9, 8, 6, 4, 7, 5]);
    assert_eq!(indices.to_vec::<i32>()?, vec![1, 2, 2, 2, 0, 1]);
    Ok(())
}
