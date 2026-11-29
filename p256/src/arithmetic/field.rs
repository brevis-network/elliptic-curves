//! Field arithmetic modulo p = 2^{224}(2^{32} − 1) + 2^{192} + 2^{96} − 1

#![allow(clippy::assign_op_pattern, clippy::op_ref)]

#[cfg_attr(target_pointer_width = "32", path = "field/field32.rs")]
#[cfg_attr(target_pointer_width = "64", path = "field/field64.rs")]
mod field_impl;

use self::field_impl::*;
use crate::{FieldBytes, NistP256};
use core::{
    fmt::{self, Debug},
    iter::{Product, Sum},
    ops::{AddAssign, MulAssign, Neg, SubAssign},
};
use elliptic_curve::{
    bigint::U256,
    ff::PrimeField,
    subtle::{Choice, ConstantTimeEq, CtOption},
};

#[cfg(not(target_os = "zkvm"))]
use core::ops::Mul;

/// Field modulus serialized as hex.
/// p = 2^{224}(2^{32} − 1) + 2^{192} + 2^{96} − 1
const MODULUS_HEX: &str = "ffffffff00000001000000000000000000000000ffffffffffffffffffffffff";

/// Constant representing the modulus.
pub const MODULUS: U256 = U256::from_be_hex(MODULUS_HEX);

/// R^2 = 2^512 mod p
const R_2: U256 =
    U256::from_be_hex("00000004fffffffdfffffffffffffffefffffffbffffffff0000000000000003");

/// An element in the finite field modulo p = 2^{224}(2^{32} − 1) + 2^{192} + 2^{96} − 1.
///
/// The internal representation is in little-endian order. Elements are always in
/// Montgomery form; i.e., FieldElement(a) = aR mod p, with R = 2^256.
#[derive(Clone, Copy)]
pub struct FieldElement(pub(crate) U256);

primeorder::impl_mont_field_element!(
    NistP256,
    FieldElement,
    FieldBytes,
    U256,
    MODULUS,
    Fe,
    fe_from_montgomery,
    fe_to_montgomery,
    fe_add,
    fe_sub,
    fe_mul,
    fe_neg,
    fe_square
);

impl FieldElement {
    /// Returns the multiplicative inverse of self, if self is non-zero.
    #[cfg(not(target_os = "zkvm"))]
    pub fn invert(&self) -> CtOption<Self> {
        CtOption::new(self.invert_unchecked(), !self.is_zero())
    }

    #[cfg(target_os = "zkvm")]
    pub fn invert(&self) -> CtOption<Self> {
        if self.is_zero().into() {
            return CtOption::new(FieldElement::ZERO, Choice::from(0));
        }

        let res = crate::call_inv_hook(self.to_bytes().as_slice(), &MODULUS_HEX);
        let result = FieldBytes::from_slice(res.as_slice());
        let result = FieldElement::from_repr(*result).unwrap();

        assert!(
            (&result * self) == FieldElement::ONE,
            "Inv hook returned invalid hint, inv is invalid."
        );

        CtOption::new(result, Choice::from(1))
    }

    /// Returns the multiplicative inverse of self.
    ///
    /// Does not check that self is non-zero.
    const fn invert_unchecked(&self) -> Self {
        // We need to find b such that b * a ≡ 1 mod p. As we are in a prime
        // field, we can apply Fermat's Little Theorem:
        //
        //    a^p         ≡ a mod p
        //    a^(p-1)     ≡ 1 mod p
        //    a^(p-2) * a ≡ 1 mod p
        //
        // Thus inversion can be implemented with a single exponentiation.

        let t111 = self.multiply(&self.multiply(&self.square()).square());
        let t111111 = t111.multiply(&t111.sqn(3));
        let x15 = t111111.sqn(6).multiply(&t111111).sqn(3).multiply(&t111);
        let x16 = x15.square().multiply(self);
        let i53 = x16.sqn(16).multiply(&x16).sqn(15);
        let x47 = x15.multiply(&i53);
        x47.multiply(&i53.sqn(17).multiply(self).sqn(143).multiply(&x47).sqn(47))
            .sqn(2)
            .multiply(self)
    }

    /// Returns the square root of self mod p, or `None` if no square root exists.
    #[cfg(not(target_os = "zkvm"))]
    pub fn sqrt(&self) -> CtOption<Self> {
        // We need to find alpha such that alpha^2 = beta mod p. For secp256r1,
        // p ≡ 3 mod 4. By Euler's Criterion, beta^(p-1)/2 ≡ 1 mod p. So:
        //
        //     alpha^2 = beta beta^((p - 1) / 2) mod p ≡ beta^((p + 1) / 2) mod p
        //     alpha = ± beta^((p + 1) / 4) mod p
        //
        // Thus sqrt can be implemented with a single exponentiation.

        let t11 = self.mul(&self.square());
        let t1111 = t11.mul(&t11.sqn(2));
        let t11111111 = t1111.mul(&t1111.sqn(4));
        let x16 = t11111111.sqn(8).mul(&t11111111);
        let sqrt = x16
            .sqn(16)
            .mul(&x16)
            .sqn(32)
            .mul(self)
            .sqn(96)
            .mul(self)
            .sqn(94);

        CtOption::new(
            sqrt,
            (&sqrt * &sqrt).ct_eq(self), // Only return Some if it's the square root.
        )
    }

    #[cfg(target_os = "zkvm")]
    pub fn sqrt(&self) -> CtOption<Self> {
        if self.is_zero().into() {
            return CtOption::new(FieldElement::ZERO, Choice::from(1));
        }

        // Which of the two roots comes back is the hook's choice.
        let (status, res) = crate::call_sqrt_hook(
            self.to_bytes().as_slice(),
            &MODULUS_HEX,
            Self::SQRT_NQR.to_bytes().as_slice(),
        );

        self.sqrt_from_hint(status, res.as_slice())
    }

    /// 3 is a non-quadratic residue for p256 basefield
    #[cfg(any(target_os = "zkvm", test))]
    const SQRT_NQR: FieldElement = FieldElement::from_u64(3);

    /// The result of `sqrt` for an element that is not zero, from the hook's answer: with a
    /// status of 1, a root of the element, and with a status of 0, a root of the element times
    /// [`Self::SQRT_NQR`], which shows that the element has none. The answer is the prover's to
    /// choose: one that does not prove its claim panics, and so does a status that is neither 0
    /// nor 1.
    #[cfg(any(target_os = "zkvm", test))]
    fn sqrt_from_hint(&self, status: u8, result: &[u8]) -> CtOption<Self> {
        let result = FieldBytes::from_slice(result);
        let result = FieldElement::from_repr(*result).unwrap();

        match status {
            0 => {
                // A root that shows a non-square is never zero.
                assert!(
                    !bool::from(result.is_zero()),
                    "Sqrt hook returned invalid hint, zero shows nothing."
                );
                assert!(
                    (&result * &result) == self * &Self::SQRT_NQR,
                    "Sqrt hook returned invalid hint, NQR root didnt match."
                );

                CtOption::new(result, Choice::from(0))
            }
            1 => {
                assert!(
                    (&result * &result) == *self,
                    "Sqrt hook returned invalid hint, sqrt is invalid."
                );

                CtOption::new(result, Choice::from(1))
            }
            _ => panic!("Sqrt hook returned invalid hint, status is neither 0 nor 1."),
        }
    }

    /// Returns self^(2^n) mod p
    const fn sqn(&self, n: usize) -> Self {
        let mut x = *self;
        let mut i = 0;
        while i < n {
            x = x.square();
            i += 1;
        }
        x
    }
}

impl PrimeField for FieldElement {
    type Repr = FieldBytes;

    const MODULUS: &'static str = MODULUS_HEX;
    const NUM_BITS: u32 = 256;
    const CAPACITY: u32 = 255;
    const TWO_INV: Self = Self::from_u64(2).invert_unchecked();
    const MULTIPLICATIVE_GENERATOR: Self = Self::from_u64(6);
    const S: u32 = 1;
    const ROOT_OF_UNITY: Self =
        Self::from_hex("ffffffff00000001000000000000000000000000fffffffffffffffffffffffe");
    const ROOT_OF_UNITY_INV: Self = Self::ROOT_OF_UNITY.invert_unchecked();
    const DELTA: Self = Self::from_u64(36);

    #[inline]
    fn from_repr(bytes: FieldBytes) -> CtOption<Self> {
        Self::from_bytes(&bytes)
    }

    #[inline]
    fn to_repr(&self) -> FieldBytes {
        self.to_bytes()
    }

    #[inline]
    fn is_odd(&self) -> Choice {
        self.is_odd()
    }
}

impl Debug for FieldElement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FieldElement(0x{:X})", &self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::FieldElement;
    use crate::{test_vectors::field::DBL_TEST_VECTORS, FieldBytes};
    use elliptic_curve::{bigint::U256, ff::PrimeField};
    use primeorder::{
        impl_field_identity_tests, impl_field_invert_tests, impl_field_sqrt_tests,
        impl_primefield_tests,
    };
    use proptest::{num, prelude::*};

    /// t = (modulus - 1) >> S
    const T: [u64; 4] = [
        0xffffffffffffffff,
        0x000000007fffffff,
        0x8000000000000000,
        0x7fffffff80000000,
    ];

    impl_field_identity_tests!(FieldElement);
    impl_field_invert_tests!(FieldElement);
    impl_field_sqrt_tests!(FieldElement);
    impl_primefield_tests!(FieldElement, T);

    /// A root of 25. The other is -5.
    fn five() -> FieldElement {
        FieldElement::from_u64(5)
    }

    fn twenty_five() -> FieldElement {
        FieldElement::from_u64(25)
    }

    #[test]
    fn sqrt_from_hint_takes_what_proves_its_claim() {
        for root in [five(), -five()] {
            let hinted = twenty_five().sqrt_from_hint(1, &root.to_bytes());
            assert_eq!(hinted.unwrap(), root);
        }

        // 3 has no root, which a root of 3 * 3 shows.
        let three = FieldElement::SQRT_NQR;
        assert!(bool::from(three.sqrt().is_none()));
        assert!(bool::from(
            three.sqrt_from_hint(0, &three.to_bytes()).is_none()
        ));
    }

    // A true root with a status that is neither 0 nor 1.

    #[test]
    #[should_panic(expected = "status is neither 0 nor 1")]
    fn sqrt_from_hint_refuses_status_2() {
        let _ = twenty_five().sqrt_from_hint(2, &five().to_bytes());
    }

    #[test]
    #[should_panic(expected = "status is neither 0 nor 1")]
    fn sqrt_from_hint_refuses_status_3() {
        let _ = twenty_five().sqrt_from_hint(3, &five().to_bytes());
    }

    #[test]
    #[should_panic(expected = "status is neither 0 nor 1")]
    fn sqrt_from_hint_refuses_status_255() {
        let _ = twenty_five().sqrt_from_hint(255, &five().to_bytes());
    }

    #[test]
    #[should_panic(expected = "sqrt is invalid")]
    fn sqrt_from_hint_refuses_a_wrong_root() {
        let _ = twenty_five().sqrt_from_hint(1, &FieldElement::ONE.to_bytes());
    }

    /// 3 is a root of 3 * 3, not of 3.
    #[test]
    #[should_panic(expected = "sqrt is invalid")]
    fn sqrt_from_hint_refuses_a_root_for_a_non_square() {
        let three = FieldElement::SQRT_NQR;
        let _ = three.sqrt_from_hint(1, &three.to_bytes());
    }

    #[test]
    #[should_panic(expected = "NQR root didnt match")]
    fn sqrt_from_hint_refuses_to_call_a_square_a_non_square() {
        let _ = twenty_five().sqrt_from_hint(0, &five().to_bytes());
    }

    #[test]
    #[should_panic]
    fn sqrt_from_hint_refuses_a_short_root() {
        let _ = twenty_five().sqrt_from_hint(1, &five().to_bytes()[1..]);
    }

    /// 5 + p, which is 5 again and is not reduced.
    #[test]
    #[should_panic]
    fn sqrt_from_hint_refuses_a_root_that_is_not_reduced() {
        use elliptic_curve::bigint::Encoding;

        let root = super::MODULUS
            .wrapping_add(&U256::from_u64(5))
            .to_be_bytes();
        let _ = twenty_five().sqrt_from_hint(1, &root);
    }

    #[test]
    #[should_panic]
    fn sqrt_from_hint_refuses_a_long_root() {
        let mut root = five().to_bytes().to_vec();
        root.push(0);
        let _ = twenty_five().sqrt_from_hint(1, &root);
    }

    #[test]
    #[should_panic]
    fn sqrt_from_hint_refuses_an_empty_root() {
        let _ = twenty_five().sqrt_from_hint(1, &[]);
    }

    /// Zero is a root of zero times anything.
    #[test]
    #[should_panic(expected = "zero shows nothing")]
    fn sqrt_from_hint_refuses_to_call_zero_a_non_square() {
        let _ = FieldElement::ZERO.sqrt_from_hint(0, &[0; 32]);
    }

    /// Every element that is not zero has an answer for exactly one of the two claims.
    #[test]
    fn sqrt_from_hint_agrees_with_sqrt() {
        let (mut squares, mut non_squares) = (0, 0);
        for i in 1..=200 {
            let x = FieldElement::from_u64(i);
            match Option::<FieldElement>::from(x.sqrt()) {
                Some(root) => {
                    squares += 1;
                    for root in [root, -root] {
                        let hinted = x.sqrt_from_hint(1, &root.to_bytes());
                        assert_eq!(hinted.unwrap(), root);
                    }
                }
                None => {
                    non_squares += 1;
                    let root = (x * FieldElement::SQRT_NQR).sqrt().unwrap();
                    for root in [root, -root] {
                        assert!(bool::from(x.sqrt_from_hint(0, &root.to_bytes()).is_none()));
                    }
                }
            }
        }
        assert!(squares > 50 && non_squares > 50, "{squares} {non_squares}");
    }

    #[test]
    fn from_bytes() {
        assert_eq!(
            FieldElement::from_bytes(&FieldBytes::default()).unwrap(),
            FieldElement::ZERO
        );
        assert_eq!(
            FieldElement::from_bytes(
                &[
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    0, 0, 0, 0, 0, 1
                ]
                .into()
            )
            .unwrap(),
            FieldElement::ONE
        );
        assert!(bool::from(
            FieldElement::from_bytes(&[0xff; 32].into()).is_none()
        ));
    }

    #[test]
    fn to_bytes() {
        assert_eq!(FieldElement::ZERO.to_bytes(), FieldBytes::default());
        assert_eq!(
            FieldElement::ONE.to_bytes(),
            [
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 1
            ]
            .into()
        );
    }

    #[test]
    fn repeated_add() {
        let mut r = FieldElement::ONE;
        for i in 0..DBL_TEST_VECTORS.len() {
            assert_eq!(r.to_bytes(), DBL_TEST_VECTORS[i].into());
            r = r + &r;
        }
    }

    #[test]
    fn repeated_double() {
        let mut r = FieldElement::ONE;
        for i in 0..DBL_TEST_VECTORS.len() {
            assert_eq!(r.to_bytes(), DBL_TEST_VECTORS[i].into());
            r = r.double();
        }
    }

    #[test]
    fn repeated_mul() {
        let mut r = FieldElement::ONE;
        let two = r + &r;
        for i in 0..DBL_TEST_VECTORS.len() {
            assert_eq!(r.to_bytes(), DBL_TEST_VECTORS[i].into());
            r = r * &two;
        }
    }

    #[test]
    fn negation() {
        let two = FieldElement::ONE.double();
        let neg_two = -two;
        assert_eq!(two + &neg_two, FieldElement::ZERO);
        assert_eq!(-neg_two, two);
    }

    #[test]
    fn pow_vartime() {
        let one = FieldElement::ONE;
        let two = one + &one;
        let four = two.square();
        assert_eq!(two.pow_vartime(&[2, 0, 0, 0]), four);
    }

    proptest! {
        /// This checks behaviour well within the field ranges, because it doesn't set the
        /// highest limb.
        #[cfg(target_pointer_width = "32")]
        #[test]
        fn add_then_sub(
            a0 in num::u32::ANY,
            a1 in num::u32::ANY,
            a2 in num::u32::ANY,
            a3 in num::u32::ANY,
            a4 in num::u32::ANY,
            a5 in num::u32::ANY,
            a6 in num::u32::ANY,
            b0 in num::u32::ANY,
            b1 in num::u32::ANY,
            b2 in num::u32::ANY,
            b3 in num::u32::ANY,
            b4 in num::u32::ANY,
            b5 in num::u32::ANY,
            b6 in num::u32::ANY,
        ) {
            let a = FieldElement(U256::from_words([a0, a1, a2, a3, a4, a5, a6, 0]));
            let b = FieldElement(U256::from_words([b0, b1, b2, b3, b4, b5, b6, 0]));
            assert_eq!(a.add(&b).sub(&a), b);
        }

        /// This checks behaviour well within the field ranges, because it doesn't set the
        /// highest limb.
        #[cfg(target_pointer_width = "64")]
        #[test]
        fn add_then_sub(
            a0 in num::u64::ANY,
            a1 in num::u64::ANY,
            a2 in num::u64::ANY,
            b0 in num::u64::ANY,
            b1 in num::u64::ANY,
            b2 in num::u64::ANY,
        ) {
            let a = FieldElement(U256::from_words([a0, a1, a2, 0]));
            let b = FieldElement(U256::from_words([b0, b1, b2, 0]));
            assert_eq!(a.add(&b).sub(&a), b);
        }
    }
}
