//! The slice of the MLIR C API (plus IREE's `mlir_interop.h`) this CLI uses to
//! edit the module an invocation holds.
//!
//! `libIREECompiler.so` exports the whole MLIR C API -- it is what IREE's
//! Python bindings are built on -- but the vendored `embedding_api.h` does
//! not declare any of it, so bindgen has nothing to generate from. These are
//! declared by hand instead, from `mlir-c/IR.h` and `mlir-c/BuiltinAttributes.h`
//! at the IREE commit in `vendor/IREE_COMMIT.txt`, and resolved from a second
//! handle on the same library (`dlopen` refcounts it, so this loads nothing
//! twice).
//!
//! Every handle type is a `struct { void *ptr; }` passed by value, which is
//! what `#[repr(C)]` over one pointer gives on every target this builds for.
//! The field names keep the C spelling so each one greps to its declaration.

#![allow(non_snake_case)]

use std::{
    ffi::{OsStr, c_char, c_void},
    marker::PhantomData,
};

macro_rules! handle {
    ($($name:ident),* $(,)?) => {$(
        #[repr(C)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name {
            pub ptr: *mut c_void,
        }

        impl $name {
            #[allow(dead_code)]
            pub fn null() -> Self {
                $name { ptr: std::ptr::null_mut() }
            }

            #[allow(dead_code)]
            pub fn is_null(self) -> bool {
                self.ptr.is_null()
            }
        }
    )*};
}

handle!(
    MlirContext,
    MlirOperation,
    MlirLocation,
    MlirAttribute,
    MlirIdentifier,
    MlirRegion,
    MlirBlock,
    MlirValue,
    MlirType,
    MlirOpOperand,
);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MlirStringRef<'a> {
    pub data: *const c_char,
    pub length: usize,
    _borrow: PhantomData<&'a [u8]>,
}

impl<'a> MlirStringRef<'a> {
    pub fn new(text: &'a str) -> Self {
        MlirStringRef {
            data: text.as_ptr().cast(),
            length: text.len(),
            _borrow: PhantomData,
        }
    }

    /// # Safety
    /// `self` must point at `length` readable bytes that outlive the copy.
    pub unsafe fn to_owned_string(self) -> String {
        if self.data.is_null() || self.length == 0 {
            return String::new();
        }
        let bytes = unsafe { std::slice::from_raw_parts(self.data.cast::<u8>(), self.length) };
        String::from_utf8_lossy(bytes).into_owned()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MlirNamedAttribute {
    pub name: MlirIdentifier,
    pub attribute: MlirAttribute,
}

/// `MlirWalkResult`.
pub const WALK_ADVANCE: u32 = 0;
/// `MlirWalkOrder::MlirWalkPreOrder`.
pub const WALK_PRE_ORDER: u32 = 0;

pub type WalkCallback = unsafe extern "C" fn(MlirOperation, *mut c_void) -> u32;

/// `MlirStringCallback`: called with successive pieces of a printed value.
pub type StringCallback = unsafe extern "C" fn(MlirStringRef<'static>, *mut c_void);

macro_rules! api {
    ($( fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)?; )*) => {
        /// Function pointers resolved from `libIREECompiler.so`. The
        /// `libloading::Library` is kept alongside so they stay valid.
        #[allow(non_snake_case)]
        pub struct MlirApi {
            _library: libloading::Library,
            $( pub $name: unsafe extern "C" fn($($ty),*) $(-> $ret)?, )*
        }

        impl MlirApi {
            /// # Safety
            /// `path` must be a `libIREECompiler.so` exporting these symbols
            /// with the signatures declared here.
            pub unsafe fn load(path: impl AsRef<OsStr>) -> Result<Self, libloading::Error> {
                let library = unsafe { libloading::Library::new(path) }?;
                $(
                    let $name = unsafe {
                        *library.get::<unsafe extern "C" fn($($ty),*) $(-> $ret)?>(
                            concat!(stringify!($name), "\0").as_bytes(),
                        )?
                    };
                )*
                Ok(MlirApi { _library: library, $($name,)* })
            }
        }
    };
}

api! {
    fn ireeCompilerInvocationExportStealModule(inv: *mut crate::bindings::iree_compiler_invocation_t) -> MlirOperation;
    fn ireeCompilerInvocationImportStealModule(inv: *mut crate::bindings::iree_compiler_invocation_t, op: MlirOperation) -> bool;

    fn mlirOperationGetContext(op: MlirOperation) -> MlirContext;
    fn mlirOperationGetName(op: MlirOperation) -> MlirIdentifier;
    fn mlirOperationGetParentOperation(op: MlirOperation) -> MlirOperation;
    fn mlirOperationGetLocation(op: MlirOperation) -> MlirLocation;
    fn mlirOperationSetLocation(op: MlirOperation, loc: MlirLocation);
    fn mlirOperationGetAttributeByName(op: MlirOperation, name: MlirStringRef<'_>) -> MlirAttribute;
    fn mlirOperationSetAttributeByName(op: MlirOperation, name: MlirStringRef<'_>, attr: MlirAttribute);
    fn mlirOperationGetNumRegions(op: MlirOperation) -> isize;
    fn mlirOperationGetNumOperands(op: MlirOperation) -> isize;
    fn mlirOperationGetNumResults(op: MlirOperation) -> isize;
    fn mlirOperationGetResult(op: MlirOperation, pos: isize) -> MlirValue;
    fn mlirValueGetType(value: MlirValue) -> MlirType;
    fn mlirTypePrint(ty: MlirType, callback: StringCallback, user_data: *mut c_void);
    fn mlirOperationGetOperand(op: MlirOperation, pos: isize) -> MlirValue;
    fn mlirOperationRemoveAttributeByName(op: MlirOperation, name: MlirStringRef<'_>) -> bool;
    fn mlirValueIsAOpResult(value: MlirValue) -> bool;
    fn mlirOpResultGetOwner(value: MlirValue) -> MlirOperation;
    fn mlirOpResultGetResultNumber(value: MlirValue) -> isize;
    fn mlirValueIsABlockArgument(value: MlirValue) -> bool;
    fn mlirValueGetFirstUse(value: MlirValue) -> MlirOpOperand;
    fn mlirOpOperandIsNull(operand: MlirOpOperand) -> bool;
    fn mlirOpOperandGetOwner(operand: MlirOpOperand) -> MlirOperation;
    fn mlirOpOperandGetNextUse(operand: MlirOpOperand) -> MlirOpOperand;
    fn mlirValueReplaceAllUsesOfWith(of: MlirValue, with: MlirValue);
    fn mlirOperationDestroy(op: MlirOperation);
    fn mlirBlockArgumentGetArgNumber(value: MlirValue) -> isize;
    fn mlirOperationGetRegion(op: MlirOperation, pos: isize) -> MlirRegion;
    fn mlirOperationWalk(op: MlirOperation, callback: WalkCallback, user_data: *mut c_void, order: u32);
    fn mlirRegionGetFirstBlock(region: MlirRegion) -> MlirBlock;
    fn mlirBlockGetNextInRegion(block: MlirBlock) -> MlirBlock;
    fn mlirBlockGetNumArguments(block: MlirBlock) -> isize;
    fn mlirBlockGetArgument(block: MlirBlock, pos: isize) -> MlirValue;
    fn mlirValueGetLocation(value: MlirValue) -> MlirLocation;
    fn mlirBlockArgumentSetLocation(value: MlirValue, loc: MlirLocation);

    // Building and removing top-level ops (the shape-set dispatcher).
    fn mlirOperationCreateParse(ctx: MlirContext, source: MlirStringRef<'_>, source_name: MlirStringRef<'_>) -> MlirOperation;
    fn mlirOperationPrint(op: MlirOperation, callback: StringCallback, user_data: *mut c_void);
    fn mlirOperationRemoveFromParent(op: MlirOperation);
    fn mlirOperationDestroy(op: MlirOperation);
    fn mlirOperationGetNextInBlock(op: MlirOperation) -> MlirOperation;
    fn mlirBlockGetFirstOperation(block: MlirBlock) -> MlirOperation;
    fn mlirBlockAppendOwnedOperation(block: MlirBlock, op: MlirOperation);
    fn mlirOperationGetNumDiscardableAttributes(op: MlirOperation) -> isize;
    fn mlirOperationGetDiscardableAttribute(op: MlirOperation, pos: isize) -> MlirNamedAttribute;
    fn mlirAttributeIsAInteger(attr: MlirAttribute) -> bool;
    fn mlirIntegerAttrGetValueInt(attr: MlirAttribute) -> i64;

    fn mlirIdentifierGet(ctx: MlirContext, text: MlirStringRef<'_>) -> MlirIdentifier;
    fn mlirIdentifierStr(ident: MlirIdentifier) -> MlirStringRef<'static>;
    fn mlirStringAttrGet(ctx: MlirContext, text: MlirStringRef<'_>) -> MlirAttribute;
    fn mlirAttributeIsAString(attr: MlirAttribute) -> bool;
    fn mlirStringAttrGetValue(attr: MlirAttribute) -> MlirStringRef<'static>;
    fn mlirAttributeIsAArray(attr: MlirAttribute) -> bool;
    fn mlirArrayAttrGetNumElements(attr: MlirAttribute) -> isize;
    fn mlirArrayAttrGetElement(attr: MlirAttribute, pos: isize) -> MlirAttribute;
    fn mlirAttributeIsADictionary(attr: MlirAttribute) -> bool;
    fn mlirAttributePrint(attr: MlirAttribute, callback: StringCallback, user_data: *mut c_void);
    fn mlirDictionaryAttrGet(ctx: MlirContext, n: isize, elements: *const MlirNamedAttribute) -> MlirAttribute;
    fn mlirDictionaryAttrGetNumElements(attr: MlirAttribute) -> isize;
    fn mlirDictionaryAttrGetElement(attr: MlirAttribute, pos: isize) -> MlirNamedAttribute;

    fn mlirLocationUnknownGet(ctx: MlirContext) -> MlirLocation;
    fn mlirLocationIsAUnknown(loc: MlirLocation) -> bool;
    fn mlirLocationIsAName(loc: MlirLocation) -> bool;
    fn mlirLocationIsAFileLineColRange(loc: MlirLocation) -> bool;
    fn mlirLocationFileLineColRangeGetFilename(loc: MlirLocation) -> MlirIdentifier;
    fn mlirLocationFileLineColRangeGetStartLine(loc: MlirLocation) -> i32;
    fn mlirLocationFileLineColRangeGetStartColumn(loc: MlirLocation) -> i32;
    fn mlirLocationNameGet(ctx: MlirContext, name: MlirStringRef<'_>, child: MlirLocation) -> MlirLocation;
    fn mlirLocationNameGetName(loc: MlirLocation) -> MlirIdentifier;
    fn mlirLocationNameGetChildLoc(loc: MlirLocation) -> MlirLocation;
    fn mlirLocationIsAFused(loc: MlirLocation) -> bool;
    fn mlirLocationFusedGet(ctx: MlirContext, n: isize, locs: *const MlirLocation, metadata: MlirAttribute) -> MlirLocation;
    fn mlirLocationFusedGetNumLocations(loc: MlirLocation) -> u32;
    fn mlirLocationFusedGetLocations(loc: MlirLocation, out: *mut MlirLocation);
    fn mlirLocationFusedGetMetadata(loc: MlirLocation) -> MlirAttribute;
    fn mlirLocationIsACallSite(loc: MlirLocation) -> bool;
    fn mlirLocationCallSiteGet(callee: MlirLocation, caller: MlirLocation) -> MlirLocation;
    fn mlirLocationCallSiteGetCallee(loc: MlirLocation) -> MlirLocation;
    fn mlirLocationCallSiteGetCaller(loc: MlirLocation) -> MlirLocation;
}
