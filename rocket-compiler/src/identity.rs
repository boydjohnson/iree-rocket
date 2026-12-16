//! What makes a `.vmfb` a function of the model and not of where it was
//! compiled: the module's name, its locations, and the build record it
//! carries (agent-docs/device-placement-design.md, "Determinism contract").
//!
//! Measured before this existed (mnv2 int8, 2026-11-28): compiling the same
//! `.mlir` from another directory changed 4.7 MB of a 4.9 MB module. Three
//! things leaked:
//!
//! - **The input path**, through every `FileLineColLoc` the parser assigns.
//!   It lands in the VM debug database (the source map) and in the DWARF of
//!   each CPU executable, which also records the path's directory.
//! - **The transform spec's path**, the same way, through ops the spec builds.
//! - **The file stem**, which IREE's `guessModuleName` turns into the name of
//!   every linked CPU executable (`renamed_linked_embedded_elf_arm_64.so`),
//!   shifting every offset after it.
//!
//! The VM module itself was already called `module`: the bytecode writer
//! falls back to that for an unnamed `builtin.module`, and the stem is only
//! consulted for executables. `--module-name` keeps `module` as its default
//! so `module.main_graph`, which the accuracy gate and the rocket-runtime
//! bindings call, keeps resolving.

use std::{collections::HashMap, ffi::c_void, fs, io::Read, path::Path};

use sha2::{Digest, Sha256};

use crate::compiler::mlir::{
    MlirApi, MlirAttribute, MlirContext, MlirLocation, MlirNamedAttribute, MlirOperation,
    MlirStringRef, WALK_ADVANCE, WALK_PRE_ORDER,
};

/// IREE's own default for an unnamed module, and what every caller in this
/// repository already resolves functions against. The command line's
/// default (`--module-name`, pip/src/rocket_compiler/options.py).
#[cfg(test)]
pub const DEFAULT_MODULE_NAME: &str = "module";

/// The module attribute IREE's VM bytecode writer serializes as module-level
/// metadata (`BytecodeModuleDef.attrs`). Only string and integer values
/// survive, which is why every entry of the build record is a string.
const REFLECTION_ATTR: &str = "iree.reflection";

/// Prefix of every build-record key, so it cannot collide with a key some
/// other pass puts in the same dictionary.
pub const RECORD_PREFIX: &str = "rocket.build.";

/// A module name has to be usable as the first half of `module.function`,
/// and as the stem of every executable's symbol and file name.
pub fn validate_module_name(name: &str) -> Result<(), String> {
    let mut chars = name.chars();
    let valid = match chars.next() {
        Some(first) => {
            (first.is_ascii_alphabetic() || first == '_')
                && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        }
        None => false,
    };
    if valid {
        Ok(())
    } else {
        Err(format!(
            "--module-name {name:?} is not a plain identifier ([A-Za-z_][A-Za-z0-9_]*): it \
             names the VM module (`{name}.main_graph`) and every executable built from it"
        ))
    }
}

/// The string `RocketSections.h` compiles into a library that understands
/// `rocket.no_npu`; see [`library_identity`].
pub const NO_NPU_MARKER: &[u8] = b"rocket.no_npu";

/// The name of the flag patch 0005 adds to IREE
/// (`iree-build/patches/0005-dispatch-creation-data-tiling-integer-batch-filters.patch`).
/// A library without it cannot restrict data tiling to int8 attention
/// matmuls, so the driver leaves data tiling off; see [`library_identity`]
/// and `cpu_target`.
pub const INT8_DATA_TILING_MARKER: &[u8] =
    b"iree-dispatch-creation-experimental-data-tiling-batch-only";

/// The name of the flag patch 0006 adds to IREE
/// (`iree-build/patches/0006-dispatch-creation-data-tiling-kinds.patch`).
/// A library without it cannot data-tile float matmuls without also tiling
/// the attention batch matmuls that fail to compile, so the driver leaves
/// float data tiling off; see `cpu_target::check_float_library`.
pub const DATA_TILING_KINDS_MARKER: &[u8] =
    b"iree-dispatch-creation-experimental-data-tiling-kinds";

/// The flag IREE patch 0007 adds
/// (`iree-build/patches/0007-dispatch-creation-encoding-out-of-convolutions.patch`).
/// Without it a data-tiled float matmul's activation encoding fuses into the
/// convolution that produces it, which then splits unevenly across workers
/// (ResNet50 `--no-offload` 833 -> 953 ms), so float data tiling needs it too.
pub const ENCODING_OUT_OF_CONVOLUTIONS_MARKER: &[u8] =
    b"iree-dispatch-creation-fuse-encoding-into-convolutions";

/// What the build record says about the library, and the capabilities the
/// driver needs to know before choosing a spec and its flags.
pub struct LibraryIdentity {
    pub sha256: String,
    /// The plugin reads `rocket.no_npu`. A library built before 2026-11-28
    /// (PR #151) does not, and `--cpu` refuses it rather than offload.
    pub no_npu_marker: bool,
    /// IREE carries patch 0005's data-tiling filters, which
    /// `--int8-data-tiling` needs.
    pub int8_data_tiling: bool,
    /// IREE carries patch 0006's `kinds` list, which `--float-data-tiling`
    /// needs.
    pub data_tiling_kinds: bool,
    /// IREE carries patch 0007's opt-out, which `--float-data-tiling` also
    /// needs.
    pub encoding_out_of_convolutions: bool,
}

impl LibraryIdentity {
    /// Both patches float data tiling needs: 0006 and 0007.
    pub fn float_data_tiling(&self) -> bool {
        self.data_tiling_kinds && self.encoding_out_of_convolutions
    }
}

/// One pass over the library: its hash, and which of the capability
/// strings ([`NO_NPU_MARKER`], [`INT8_DATA_TILING_MARKER`],
/// [`DATA_TILING_KINDS_MARKER`], [`ENCODING_OUT_OF_CONVOLUTIONS_MARKER`]) are
/// in it.
pub fn library_identity(path: &Path) -> Result<LibraryIdentity, String> {
    let mut file =
        fs::File::open(path).map_err(|err| format!("failed to open {}: {err}", path.display()))?;
    let markers = [
        NO_NPU_MARKER,
        INT8_DATA_TILING_MARKER,
        DATA_TILING_KINDS_MARKER,
        ENCODING_OUT_OF_CONVOLUTIONS_MARKER,
    ];
    let longest = markers.iter().map(|marker| marker.len()).max().unwrap_or(1);
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut carry: Vec<u8> = Vec::new();
    let mut found = [false; 4];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        if found.iter().any(|seen| !seen) {
            // Search the previous chunk's tail plus this chunk, so a marker
            // split across two reads is still seen.
            carry.extend_from_slice(&buffer[..read]);
            for (seen, marker) in found.iter_mut().zip(markers) {
                *seen = *seen || carry.windows(marker.len()).any(|window| window == marker);
            }
            let keep = longest - 1;
            if carry.len() > keep {
                carry.drain(..carry.len() - keep);
            }
        }
    }
    Ok(LibraryIdentity {
        sha256: format!("sha256:{:x}", hasher.finalize()),
        no_npu_marker: found[0],
        int8_data_tiling: found[1],
        data_tiling_kinds: found[2],
        encoding_out_of_convolutions: found[3],
    })
}

/// `sha256:<hex>` of a string.
pub fn sha256_text(text: &str) -> String {
    format!("sha256:{:x}", Sha256::digest(text.as_bytes()))
}

/// `sha256:<hex>` of a file's contents, streamed so a 300 MB library is not
/// read into memory at once.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file =
        fs::File::open(path).map_err(|err| format!("failed to open {}: {err}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

/// Everything a `.vmfb` needs to say how to reproduce it, and nothing that
/// depends on where or when it was built: no paths, no host, no time.
/// Entries are kept in the order they were added, which is fixed by the code
/// that builds the record, so the serialized dictionary is too.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BuildRecord {
    pub entries: Vec<(String, String)>,
}

impl BuildRecord {
    pub fn push(&mut self, key: &str, value: impl Into<String>) {
        self.entries
            .push((format!("{RECORD_PREFIX}{key}"), value.into()));
    }
}

/// Names the module and attaches the build record to it as
/// `iree.reflection` entries, merged over any the input already carries.
///
/// Done right after parsing, before any pass runs, so everything that reads
/// the name (IREE's `guessModuleName`, which names the linked CPU executables)
/// sees this one rather than the input file's stem.
pub fn set_module_identity(api: &MlirApi, module: MlirOperation, name: &str, record: &BuildRecord) {
    unsafe {
        let context = (api.mlirOperationGetContext)(module);
        let name_attr = (api.mlirStringAttrGet)(context, MlirStringRef::new(name));
        (api.mlirOperationSetAttributeByName)(module, MlirStringRef::new("sym_name"), name_attr);

        let mut entries: Vec<MlirNamedAttribute> = Vec::new();
        let existing =
            (api.mlirOperationGetAttributeByName)(module, MlirStringRef::new(REFLECTION_ATTR));
        if !existing.is_null() && (api.mlirAttributeIsADictionary)(existing) {
            for i in 0..(api.mlirDictionaryAttrGetNumElements)(existing) {
                let element = (api.mlirDictionaryAttrGetElement)(existing, i);
                let key = (api.mlirIdentifierStr)(element.name).to_owned_string();
                if !record.entries.iter().any(|(k, _)| *k == key) {
                    entries.push(element);
                }
            }
        }
        for (key, value) in &record.entries {
            entries.push(MlirNamedAttribute {
                name: (api.mlirIdentifierGet)(context, MlirStringRef::new(key)),
                attribute: (api.mlirStringAttrGet)(context, MlirStringRef::new(value)),
            });
        }
        // `DictionaryAttr::get` sorts by key, so the serialized order does not
        // depend on the order above. It must not see a key twice, which is why
        // an input entry the record also sets was skipped: the record wins.
        let dictionary =
            (api.mlirDictionaryAttrGet)(context, entries.len() as isize, entries.as_ptr());
        (api.mlirOperationSetAttributeByName)(
            module,
            MlirStringRef::new(REFLECTION_ATTR),
            dictionary,
        );
    }
}

/// What [`strip_file_locations`] did, for the one line the CLI prints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StripStats {
    pub operations: usize,
    pub arguments: usize,
    /// Distinct locations that held a file position (or a kind the C API
    /// cannot see into) and were rewritten.
    pub rewritten: usize,
}

/// Replaces every file position in the module's locations with
/// `UnknownLoc`, keeping each `NameLoc` (an ONNX node's name), `FusedLoc`
/// and `CallSiteLoc` around what is left. Covers operations and block
/// arguments.
///
/// `FusedLoc::get` drops unknown members and collapses a singleton, so a
/// fused location of one node name and the file position the parser gave it
/// comes out as just the name.
///
/// A location kind the C API has no predicate for (`OpaqueLoc`) is replaced
/// as well: nothing can show it holds no path, and nothing in this pipeline
/// creates one.
pub fn strip_file_locations(api: &MlirApi, module: MlirOperation) -> StripStats {
    struct Walk<'a> {
        api: &'a MlirApi,
        context: MlirContext,
        unknown: MlirLocation,
        memo: HashMap<MlirLocation, MlirLocation>,
        stats: StripStats,
    }

    impl Walk<'_> {
        fn rewrite(&mut self, loc: MlirLocation) -> MlirLocation {
            if let Some(done) = self.memo.get(&loc) {
                return *done;
            }
            let api = self.api;
            let rewritten = unsafe {
                if (api.mlirLocationIsAUnknown)(loc) {
                    loc
                } else if (api.mlirLocationIsAName)(loc) {
                    let child = (api.mlirLocationNameGetChildLoc)(loc);
                    let new_child = self.rewrite(child);
                    if new_child == child {
                        loc
                    } else {
                        let name = (api.mlirIdentifierStr)((api.mlirLocationNameGetName)(loc));
                        (api.mlirLocationNameGet)(self.context, name, new_child)
                    }
                } else if (api.mlirLocationIsAFused)(loc) {
                    let count = (api.mlirLocationFusedGetNumLocations)(loc) as usize;
                    let mut members = vec![
                        MlirLocation {
                            ptr: std::ptr::null_mut()
                        };
                        count
                    ];
                    (api.mlirLocationFusedGetLocations)(loc, members.as_mut_ptr());
                    let new_members: Vec<MlirLocation> =
                        members.iter().map(|member| self.rewrite(*member)).collect();
                    if new_members == members {
                        loc
                    } else {
                        let metadata: MlirAttribute = (api.mlirLocationFusedGetMetadata)(loc);
                        (api.mlirLocationFusedGet)(
                            self.context,
                            new_members.len() as isize,
                            new_members.as_ptr(),
                            metadata,
                        )
                    }
                } else if (api.mlirLocationIsACallSite)(loc) {
                    let callee = (api.mlirLocationCallSiteGetCallee)(loc);
                    let caller = (api.mlirLocationCallSiteGetCaller)(loc);
                    let (new_callee, new_caller) = (self.rewrite(callee), self.rewrite(caller));
                    if new_callee == callee && new_caller == caller {
                        loc
                    } else {
                        (api.mlirLocationCallSiteGet)(new_callee, new_caller)
                    }
                } else {
                    // A FileLineColRange, or a kind we cannot inspect.
                    self.unknown
                }
            };
            if rewritten != loc {
                self.stats.rewritten += 1;
            }
            self.memo.insert(loc, rewritten);
            rewritten
        }

        fn visit(&mut self, op: MlirOperation) {
            let api = self.api;
            unsafe {
                let loc = (api.mlirOperationGetLocation)(op);
                let new_loc = self.rewrite(loc);
                if new_loc != loc {
                    (api.mlirOperationSetLocation)(op, new_loc);
                }
                self.stats.operations += 1;
                for r in 0..(api.mlirOperationGetNumRegions)(op) {
                    let region = (api.mlirOperationGetRegion)(op, r);
                    let mut block = (api.mlirRegionGetFirstBlock)(region);
                    while !block.is_null() {
                        for a in 0..(api.mlirBlockGetNumArguments)(block) {
                            let argument = (api.mlirBlockGetArgument)(block, a);
                            let loc = (api.mlirValueGetLocation)(argument);
                            let new_loc = self.rewrite(loc);
                            if new_loc != loc {
                                (api.mlirBlockArgumentSetLocation)(argument, new_loc);
                            }
                            self.stats.arguments += 1;
                        }
                        block = (api.mlirBlockGetNextInRegion)(block);
                    }
                }
            }
        }
    }

    unsafe extern "C" fn callback(op: MlirOperation, user_data: *mut c_void) -> u32 {
        let walk = unsafe { &mut *user_data.cast::<Walk<'_>>() };
        walk.visit(op);
        WALK_ADVANCE
    }

    let context = unsafe { (api.mlirOperationGetContext)(module) };
    let mut walk = Walk {
        api,
        context,
        unknown: unsafe { (api.mlirLocationUnknownGet)(context) },
        memo: HashMap::new(),
        stats: StripStats::default(),
    };
    unsafe {
        (api.mlirOperationWalk)(
            module,
            callback,
            (&mut walk as *mut Walk<'_>).cast(),
            WALK_PRE_ORDER,
        )
    };
    walk.stats
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha256_hex(bytes: &[u8]) -> String {
        format!("sha256:{:x}", Sha256::digest(bytes))
    }

    #[test]
    fn module_names_are_plain_identifiers() {
        for good in ["module", "model", "_m", "mnv2_int8"] {
            validate_module_name(good).unwrap_or_else(|e| panic!("{good}: {e}"));
        }
        for bad in ["", "2x", "a.b", "my-model", "a b", "módulo"] {
            assert!(
                validate_module_name(bad).is_err(),
                "{bad:?} must be refused"
            );
        }
    }

    #[test]
    fn sha256_matches_a_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn a_streamed_file_hash_matches_the_in_memory_one() {
        let path = std::env::temp_dir().join(format!("rocket-identity-{}", std::process::id()));
        let bytes: Vec<u8> = (0..3_000_000u32).map(|i| (i % 251) as u8).collect();
        fs::write(&path, &bytes).unwrap();
        assert_eq!(sha256_file(&path).unwrap(), sha256_hex(&bytes));
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn the_library_scan_finds_a_marker_split_across_reads() {
        let path =
            std::env::temp_dir().join(format!("rocket-identity-marker-{}", std::process::id()));
        // The marker straddles the 1 MiB read boundary.
        let mut bytes = vec![0u8; (1 << 20) - 5];
        bytes.extend_from_slice(NO_NPU_MARKER);
        bytes.extend_from_slice(&[7u8; 100]);
        fs::write(&path, &bytes).unwrap();
        let identity = library_identity(&path).unwrap();
        assert!(identity.no_npu_marker);
        assert!(!identity.int8_data_tiling);
        assert_eq!(identity.sha256, sha256_hex(&bytes));
        fs::write(&path, vec![1u8; 3 << 20]).unwrap();
        assert!(!library_identity(&path).unwrap().no_npu_marker);
        // The longer marker straddles the boundary too.
        let mut bytes = vec![0u8; (1 << 20) - 20];
        bytes.extend_from_slice(INT8_DATA_TILING_MARKER);
        bytes.extend_from_slice(&[7u8; 100]);
        fs::write(&path, &bytes).unwrap();
        let identity = library_identity(&path).unwrap();
        assert!(identity.int8_data_tiling);
        assert!(!identity.no_npu_marker);
        assert!(!identity.data_tiling_kinds);
        let mut bytes = vec![0u8; (1 << 20) - 9];
        bytes.extend_from_slice(DATA_TILING_KINDS_MARKER);
        fs::write(&path, &bytes).unwrap();
        let identity = library_identity(&path).unwrap();
        assert!(identity.data_tiling_kinds);
        assert!(!identity.float_data_tiling());
        bytes.extend_from_slice(ENCODING_OUT_OF_CONVOLUTIONS_MARKER);
        fs::write(&path, &bytes).unwrap();
        assert!(library_identity(&path).unwrap().float_data_tiling());
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn record_keys_are_prefixed_and_ordered_as_pushed() {
        let mut record = BuildRecord::default();
        record.push("b", "2");
        record.push("a", "1");
        assert_eq!(
            record.entries,
            vec![
                ("rocket.build.b".to_string(), "2".to_string()),
                ("rocket.build.a".to_string(), "1".to_string()),
            ]
        );
    }
}
