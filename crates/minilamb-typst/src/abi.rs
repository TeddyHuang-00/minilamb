//! Minimal Typst plugin protocol shim for `wasm32-unknown-unknown`.

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "typst_env")]
unsafe extern "C" {
    fn wasm_minimal_protocol_write_args_to_buffer(ptr: *mut u8);
    fn wasm_minimal_protocol_send_result_to_host(ptr: *const u8, len: usize);
}

#[cfg(target_arch = "wasm32")]
fn dispatch_one(arg_len: usize, f: fn(&[u8]) -> Result<Vec<u8>, String>) -> i32 {
    let mut buf = vec![0u8; arg_len];
    if arg_len > 0 {
        unsafe {
            wasm_minimal_protocol_write_args_to_buffer(buf.as_mut_ptr());
        }
    }
    match f(&buf) {
        Ok(out) => {
            unsafe {
                wasm_minimal_protocol_send_result_to_host(out.as_ptr(), out.len());
            }
            0
        }
        Err(err) => {
            let bytes = err.into_bytes();
            unsafe {
                wasm_minimal_protocol_send_result_to_host(bytes.as_ptr(), bytes.len());
            }
            1
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn session_init(arg_len: usize) -> i32 {
    dispatch_one(arg_len, crate::api::session_init)
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn session_exec(arg_len: usize) -> i32 {
    dispatch_one(arg_len, crate::api::session_exec)
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn eval(arg_len: usize) -> i32 {
    dispatch_one(arg_len, crate::api::eval)
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn run(arg_len: usize) -> i32 {
    dispatch_one(arg_len, crate::api::run)
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn trace(arg_len: usize) -> i32 {
    dispatch_one(arg_len, crate::api::trace)
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn env(arg_len: usize) -> i32 {
    dispatch_one(arg_len, crate::api::env)
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn ast(arg_len: usize) -> i32 {
    dispatch_one(arg_len, crate::api::ast)
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn eval_str(arg_len: usize) -> i32 {
    dispatch_one(arg_len, crate::api::eval_str)
}
