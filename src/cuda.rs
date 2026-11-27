//! A minimal binding to the CUDA driver API (`libcuda.so`), with no crate
//! dependencies. It loads the cubin that `build.rs` compiles.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::marker::PhantomData;

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevicePtr = u64;

#[link(name = "cuda")]
unsafe extern "C" {
    fn cuInit(flags: c_uint) -> CuResult;
    fn cuDeviceGet(dev: *mut CuDevice, ordinal: c_int) -> CuResult;
    fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CuDevice) -> CuResult;
    fn cuDeviceGetAttribute(value: *mut c_int, attrib: c_int, dev: CuDevice) -> CuResult;
    fn cuDevicePrimaryCtxRetain(ctx: *mut CuContext, dev: CuDevice) -> CuResult;
    fn cuDevicePrimaryCtxRelease_v2(dev: CuDevice) -> CuResult;
    fn cuCtxSetCurrent(ctx: CuContext) -> CuResult;
    fn cuCtxSynchronize() -> CuResult;
    fn cuModuleLoadData(module: *mut CuModule, image: *const c_void) -> CuResult;
    fn cuModuleUnload(module: CuModule) -> CuResult;
    fn cuModuleGetFunction(f: *mut CuFunction, module: CuModule, name: *const c_char) -> CuResult;
    fn cuMemAlloc_v2(ptr: *mut CuDevicePtr, bytes: usize) -> CuResult;
    fn cuMemFree_v2(ptr: CuDevicePtr) -> CuResult;
    fn cuMemcpyHtoD_v2(dst: CuDevicePtr, src: *const c_void, bytes: usize) -> CuResult;
    fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CuDevicePtr, bytes: usize) -> CuResult;
    fn cuMemsetD8_v2(dst: CuDevicePtr, value: u8, bytes: usize) -> CuResult;
    #[allow(clippy::too_many_arguments)]
    fn cuLaunchKernel(
        f: CuFunction,
        grid_x: c_uint,
        grid_y: c_uint,
        grid_z: c_uint,
        block_x: c_uint,
        block_y: c_uint,
        block_z: c_uint,
        shared_bytes: c_uint,
        stream: *mut c_void,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CuResult;
    fn cuGetErrorName(err: CuResult, name: *mut *const c_char) -> CuResult;
}

const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
const ATTR_CC_MAJOR: c_int = 75;
const ATTR_CC_MINOR: c_int = 76;

/// The cubin that `build.rs` compiles from `cuda/env_kernels.cu`.
pub static CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/env_kernels.cubin"));
/// The nvcc command and the complete `-Xptxas -v` report of the build.
pub static PTXAS_REPORT: &str = include_str!(concat!(env!("OUT_DIR"), "/ptxas.txt"));

fn check(r: CuResult, what: &str) -> Result<(), String> {
    if r == 0 {
        return Ok(());
    }
    let mut name: *const c_char = std::ptr::null();
    // SAFETY: cuGetErrorName writes a pointer to a static string or leaves it null.
    let text = unsafe {
        if cuGetErrorName(r, &mut name) == 0 && !name.is_null() {
            CStr::from_ptr(name).to_string_lossy().into_owned()
        } else {
            format!("CUresult {r}")
        }
    };
    Err(format!("{what}: {text}"))
}

/// The primary context of device 0, with the kernel module loaded. The
/// context is current on the thread that calls `Gpu::new`; use a `Gpu` on that
/// thread only.
pub struct Gpu {
    dev: CuDevice,
    module: CuModule,
}

impl Gpu {
    pub fn new() -> Result<Gpu, String> {
        // SAFETY: plain driver API calls with valid out-pointers.
        unsafe {
            check(cuInit(0), "cuInit")?;
            let mut dev = 0;
            check(cuDeviceGet(&mut dev, 0), "cuDeviceGet")?;
            let mut ctx: CuContext = std::ptr::null_mut();
            check(
                cuDevicePrimaryCtxRetain(&mut ctx, dev),
                "cuDevicePrimaryCtxRetain",
            )?;
            check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent")?;
            // Copy the image to an 8-byte aligned buffer for the ELF loader.
            let mut image = vec![0u64; CUBIN.len().div_ceil(8)];
            std::ptr::copy_nonoverlapping(
                CUBIN.as_ptr(),
                image.as_mut_ptr().cast::<u8>(),
                CUBIN.len(),
            );
            let mut module: CuModule = std::ptr::null_mut();
            check(
                cuModuleLoadData(&mut module, image.as_ptr().cast()),
                "cuModuleLoadData",
            )?;
            Ok(Gpu { dev, module })
        }
    }

    pub fn name(&self) -> String {
        let mut buf = [0 as c_char; 256];
        // SAFETY: the buffer length is passed to the driver.
        unsafe {
            if cuDeviceGetName(buf.as_mut_ptr(), buf.len() as c_int, self.dev) != 0 {
                return String::from("?");
            }
            CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
        }
    }

    fn attr(&self, a: c_int) -> i32 {
        let mut v = -1;
        // SAFETY: valid out-pointer.
        unsafe { cuDeviceGetAttribute(&mut v, a, self.dev) };
        v
    }

    /// The compute capability (major, minor).
    pub fn compute_capability(&self) -> (i32, i32) {
        (self.attr(ATTR_CC_MAJOR), self.attr(ATTR_CC_MINOR))
    }

    pub fn sm_count(&self) -> i32 {
        self.attr(ATTR_MULTIPROCESSOR_COUNT)
    }

    /// Launches `name` on a 1D grid and waits for it.
    ///
    /// # Safety
    /// `args` must match the kernel parameters in count, order and type, and
    /// each element must point to a live value of that type.
    pub unsafe fn launch(
        &self,
        name: &str,
        grid: u32,
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let mut f: CuFunction = std::ptr::null_mut();
        // SAFETY: the caller guarantees the argument list (see above).
        unsafe {
            check(
                cuModuleGetFunction(&mut f, self.module, cname.as_ptr()),
                name,
            )?;
            check(
                cuLaunchKernel(
                    f,
                    grid,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                name,
            )?;
            check(cuCtxSynchronize(), name)
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: the module and the context reference belong to this value.
        unsafe {
            cuModuleUnload(self.module);
            cuDevicePrimaryCtxRelease_v2(self.dev);
        }
    }
}

/// A device buffer of `len` values of `T`. Create, use and drop it on the
/// thread of its `Gpu`.
pub struct DevBuf<T: Copy> {
    ptr: CuDevicePtr,
    len: usize,
    _t: PhantomData<T>,
}

impl<T: Copy> DevBuf<T> {
    /// A zero-filled buffer.
    pub fn zeros(_gpu: &Gpu, len: usize) -> Result<Self, String> {
        let bytes = (len * size_of::<T>()).max(1);
        let mut ptr = 0;
        // SAFETY: valid out-pointer; the size is at least one byte.
        unsafe {
            check(cuMemAlloc_v2(&mut ptr, bytes), "cuMemAlloc")?;
            check(cuMemsetD8_v2(ptr, 0, bytes), "cuMemsetD8")?;
        }
        Ok(DevBuf {
            ptr,
            len,
            _t: PhantomData,
        })
    }

    pub fn from_slice(gpu: &Gpu, data: &[T]) -> Result<Self, String> {
        let b = Self::zeros(gpu, data.len())?;
        // SAFETY: the device buffer holds data.len() values.
        unsafe {
            check(
                cuMemcpyHtoD_v2(b.ptr, data.as_ptr().cast(), size_of_val(data)),
                "cuMemcpyHtoD",
            )?;
        }
        Ok(b)
    }

    pub fn to_vec(&self) -> Result<Vec<T>, String> {
        let mut v = Vec::<T>::with_capacity(self.len);
        // SAFETY: the copy writes exactly len values, then the length is set.
        unsafe {
            check(
                cuMemcpyDtoH_v2(v.as_mut_ptr().cast(), self.ptr, self.len * size_of::<T>()),
                "cuMemcpyDtoH",
            )?;
            v.set_len(self.len);
        }
        Ok(v)
    }

    /// A pointer to the device address, for a kernel argument list.
    pub fn arg(&mut self) -> *mut c_void {
        (&mut self.ptr as *mut CuDevicePtr).cast()
    }
}

impl<T: Copy> Drop for DevBuf<T> {
    fn drop(&mut self) {
        // SAFETY: the allocation belongs to this value.
        unsafe {
            cuMemFree_v2(self.ptr);
        }
    }
}
