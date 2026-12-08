module fmodule
    !$ use omp_lib
    implicit none

    DOUBLE PRECISION :: fill_value=0d0
    INTEGER :: numthreads = -1

    !double precision, allocatable :: module_alpha(:, :, :)
    !integer, allocatable :: module_image(:, :, :, :)
    !double precision, allocatable :: temp_image(:, :, :)

    ! Routines marked with `!f2py threadsafe` release the Python GIL while
    ! they run, so several Python threads can call them at the same time.
    ! They must therefore only work on their arguments and local variables,
    ! never write to module variables like `numthreads`.

    contains


subroutine set_threads()
    implicit none
    if (numthreads .eq. -1) then
        !$ numthreads = omp_get_max_threads()
    endif
    if (numthreads < 1) then
        numthreads = 1
    endif

end subroutine set_threads



! FLOYD-STEINBERG DITHERING
!
! dithers the input image of shape nx, ny to the same-shape output image.
! input should be double precision with values between 0.0 and 1.0
! output will only have 0.0 or 1.0
subroutine dither(input, output, nx, ny)
!f2py threadsafe
    integer, intent(in) :: nx, ny
    double precision, intent(in) :: input(nx, ny)
    double precision, intent(out) :: output(nx, ny)
    
    integer :: ix, iy, new
    double precision :: error, old
    
    
    output = input
    
    do iy=1, ny
        do ix=1, nx
            old = output(ix, iy)
            if (old > 0.5) then
                new = 1.0
            else
                new = 0.0
            endif
            output(ix, iy) = new
            error = old - new
    
            if (ix < nx) then
                output(ix+1, iy) = output(ix+1, iy) + error * 0.4375 ! 7/16 
            endif 
            if (iy < ny) then
                if (ix > 1) then
                    output(ix-1, iy+1) = output(ix-1, iy+1) + error * 0.1875 ! 3/16
                endif
                output(ix, iy+1) = output(ix, iy+1) + error * 0.3125 ! 5/16 
                if (ix < nx) then
                    output(ix+1, iy+1) = output(ix+1, iy+1) + error * 0.0625 ! 1 / 16
                endif
            endif
        end do
    end do
                    
    end subroutine dither



! 3-density FLOYD-STEINBERG DITHERING
!
! dither the input densities of shape nx, ny to the same-shape output image that is dithered, 
! containing just one color in each pixel.
! input should be double precision with values between 0.0 and 1.0
! output will only have 0.0 or 1.0
subroutine dither_colors(input, output, nx, ny, nc)
!f2py threadsafe
    integer, intent(in) :: nx, ny, nc
    double precision, intent(in) :: input(nx, ny, nc)
    double precision, intent(out) :: output(nx, ny, nc)
    
    integer :: ix, iy, idx(1)
    double precision :: error(nc), old(nc), new(nc)
    
    output = input
    
    do iy=1, ny
        do ix=1, nx
            old = output(ix, iy, :)
            new = 0.0
            ! we first put all over the threshold to 1.0
            WHERE(old > 0.5) new = 1.0

            ! but there can be only one, so if there are more, we take the largest
            if (sum(new) > 1.0) then
                new = 0.0
                idx = maxloc(old)
                if (old(idx(1)) > 0.5) then
                    new(idx(1)) = 1.0
                endif
            endif

            ! copy over and define error
            output(ix, iy, :) = new
            error = old - new

            ! distribute error to neighbors
            if (ix < nx) then
                output(ix+1, iy, :) = output(ix+1, iy, :) + error * 0.4375 ! 7/16 
            endif 
            if (iy < ny) then
                if (ix > 1) then
                    output(ix-1, iy+1, :) = output(ix-1, iy+1, :) + error * 0.1875 ! 3/16
                endif
                output(ix, iy+1, :) = output(ix, iy+1, :) + error * 0.3125 ! 5/16 
                if (ix < nx) then
                    output(ix+1, iy+1, :) = output(ix+1, iy+1, :) + error * 0.0625 ! 1 / 16
                endif
            endif
        end do
    end do
                        
end subroutine dither_colors


! Dithers an image with transparency to a palette of `npal` colors plus a
! transparent material. Every pixel is decided in two steps, both with
! Floyd-Steinberg error diffusion:
!   1. material or transparent: the opacity `alpha` (0...1) is dithered to 1 or 0
!   2. for material pixels only: the closest palette color to the color `rgb`
!      (squared distance, not premultiplied with alpha)
! This way, a region with 30% opacity gets ~30% material pixels, and those get
! the colors of the region. Deciding both in one step (with premultiplied
! colors) would favor dark palette colors for semi-transparent pixels.
! The color error is only passed on by pixels that are not fully transparent,
! so colors do not leak through transparent regions.
! rgb(nc, nx, ny): colors, alpha(nx, ny): opacity, pal(nc, npal): palette.
! idx(nx, ny): 0-based palette index, `npal` means transparent.
subroutine dither_rgba(rgb, alpha, pal, idx, nc, nx, ny, npal)
!f2py threadsafe
    implicit none
    integer, intent(in) :: nc, nx, ny, npal
    double precision, intent(in) :: rgb(nc, nx, ny), alpha(nx, ny), pal(nc, npal)
    integer, intent(out) :: idx(nx, ny)
    double precision, allocatable :: err_c(:, :, :), err_a(:, :)
    double precision :: col(nc), ec(nc), ea, a, dist, best
    double precision, parameter :: w(4) = (/ 7d0, 3d0, 5d0, 1d0 /) / 16d0
    integer :: ix, iy, k, kbest

    allocate(err_c(nc, nx, ny), err_a(nx, ny))
    err_c = 0d0
    err_a = 0d0

    do iy = 1, ny
        do ix = 1, nx
            ! 1. material or transparent
            a = alpha(ix, iy) + err_a(ix, iy)
            ec = 0d0
            if (a >= 0.5d0) then
                ! 2. which color
                col = rgb(:, ix, iy) + err_c(:, ix, iy)
                best = huge(best)
                kbest = 1
                do k = 1, npal
                    dist = sum((col - pal(:, k))**2)
                    if (dist < best) then
                        best = dist
                        kbest = k
                    endif
                enddo
                idx(ix, iy) = kbest - 1
                ec = col - pal(:, kbest)
                ea = a - 1d0
            else
                idx(ix, iy) = npal
                ea = a
                ! no color placed: pass on the color error that arrived here,
                ! unless the pixel is fully transparent
                if (alpha(ix, iy) > 0d0) ec = err_c(:, ix, iy)
            endif

            ! distribute the errors to the neighbors
            if (ix < nx) then
                err_a(ix+1, iy) = err_a(ix+1, iy) + ea * w(1)
                err_c(:, ix+1, iy) = err_c(:, ix+1, iy) + ec * w(1)
            endif
            if (iy < ny) then
                if (ix > 1) then
                    err_a(ix-1, iy+1) = err_a(ix-1, iy+1) + ea * w(2)
                    err_c(:, ix-1, iy+1) = err_c(:, ix-1, iy+1) + ec * w(2)
                endif
                err_a(ix, iy+1) = err_a(ix, iy+1) + ea * w(3)
                err_c(:, ix, iy+1) = err_c(:, ix, iy+1) + ec * w(3)
                if (ix < nx) then
                    err_a(ix+1, iy+1) = err_a(ix+1, iy+1) + ea * w(4)
                    err_c(:, ix+1, iy+1) = err_c(:, ix+1, iy+1) + ec * w(4)
                endif
            endif
        enddo
    enddo

    deallocate(err_c, err_a)
end subroutine dither_rgba
    

! _____________________________________________________________________________
! this routine is for a correlated search within an ordered table:
! it starts with a first guess and then does increasing steps until the borders
! are placed around the intended value
! then a bisection search begins
!
! INPUT:    xx()    = the array containing the ordered values
!            n      = size of xx
!            x      = the search value
!            jlo    = first quess for the position of x in xx
!
! RETURNS:    jlo   = the position left of x in xx
!                   = 0     if x < xx(1)
!                   = n     if x > xx(n)
!
! based on the hunt routine from "Numerical Recipes in Fortran 77"
! _____________________________________________________________________________
subroutine hunt(xx, n, x, jlo)
    integer                 :: n
    doubleprecision, intent(in)     :: x,xx(1:n)
    integer,intent(inout)           :: jlo
    integer                         :: inc,jhi,jm
    logical ascnd

    ascnd = xx(n).gt.xx(1)

    if ((jlo .le. 0) .or. (jlo .gt. n)) then    ! if guess is bad proceed with biscetion
        jlo = 0
        jhi = n+1
    else                            ! if quess is ok: hunt
            inc=1                    ! set the increment to 1
            if(x.ge.xx(jlo).eqv.ascnd) then ! hunt up
                    do
                        jhi = jlo + inc        ! jump with j_hi to j_lo + inc

                        if (jhi.gt.n) then     ! if j_hi out of bounds: set j_hi and stop hunting
                            jhi = n + 1
                            exit
                        else if (x.ge.xx(jhi).eqv.ascnd) then ! if we are still too low
                            jlo = jhi
                            inc = inc+inc     ! increase step
                        else
                            exit            ! exit if j_hi not out of bounds and x less xx(j_hi)
                        endif
                    enddo
            else                            ! hunt down
                    jhi = jlo
                    do
                        jlo = jhi - inc     ! jump with j_lo to j_hi - inc
                        if (jlo.lt.1) then     ! if out of bounds: stop hunting
                            jlo=0
                            exit
                        else if (x.lt.xx(jlo).eqv.ascnd) then ! if we are still too high
                            jhi=jlo
                            inc=inc+inc     ! increase step and retry
                        else
                            exit            ! or exit
                        endif
                    enddo
            endif
    endif

    ! start of bisection
    do
        if (jhi-jlo.eq.1) exit

        jm=(jhi+jlo)/2
        if (x.gt.xx(jm).eqv.ascnd) then
            jlo = jm
        else
            jhi = jm
        endif
    enddo
end subroutine hunt
! =============================================================================

! =============================================================================
! finds the index range [i0, i1] of all grid points xg with
! x0 - dx <= xg <= x0 + dx (ascending grid). The range is empty (i0 > i1)
! if no grid point is within. i0 and i1 are also used as initial guesses
! for `hunt`, so passing in the values from the previous call speeds things up.
! =============================================================================
subroutine cutoff_range(xg, n, x0, dx, i0, i1)
    implicit none
    integer, intent(in) :: n
    double precision, intent(in) :: xg(n), x0, dx
    integer, intent(inout) :: i0, i1
    double precision :: lo, hi

    lo = x0 - dx
    hi = x0 + dx

    ! hunt brackets the value to within one cell, but it is not consistent
    ! about points exactly on the boundary. We therefore fix the result
    ! locally: i0 = first point >= lo, i1 = last point <= hi.

    call hunt(xg, n, lo, i0)
    i0 = min(max(i0, 1), n)
    do while (i0 > 1)
        if (xg(i0 - 1) < lo) exit
        i0 = i0 - 1
    enddo
    do while (i0 <= n)
        if (xg(i0) >= lo) exit
        i0 = i0 + 1
    enddo

    call hunt(xg, n, hi, i1)
    i1 = min(max(i1, 1), n)
    do while (i1 < n)
        if (xg(i1 + 1) > hi) exit
        i1 = i1 + 1
    enddo
    do while (i1 >= 1)
        if (xg(i1) <= hi) exit
        i1 = i1 - 1
    enddo
end subroutine cutoff_range
! =============================================================================

subroutine interpolate(x, y, z, vals, points, nx, ny, nz, np, newvals)
!f2py threadsafe
implicit none
INTEGER, INTENT(in) :: nx, ny, nz, np
DOUBLE PRECISION, INTENT(in) :: vals(1:nx, 1:ny, 1:nz)
DOUBLE PRECISION, INTENT(in) :: x(1:nx)
DOUBLE PRECISION, INTENT(in) :: y(1:ny)
DOUBLE PRECISION, INTENT(in) :: z(1:nz)
DOUBLE PRECISION, INTENT(in) :: points(1:np, 1:3) 
DOUBLE PRECISION, INTENT(out) ::  newvals(1:np)
INTEGER :: ix, iy, iz, ip
DOUBLE PRECISION :: xd, yd, zd
DOUBLE PRECISION :: c00, c01, c10, c11, c0, c1

call set_threads()

!$OMP PARALLEL NUM_THREADS(numthreads) PRIVATE(ix, iy, iz, ip, xd, yd, zd, c00,c01,c10,c11,c0,c1) SHARED(newvals)
ix = 1
iy = 1
iz = 1
!$OMP DO
do ip = 1, np

    ! find the left indices and return zero if any one is out of range

    if ( &
         & (points(ip, 1) .lt. x(1)) .or. (points(ip, 1) .gt. x(nx)) .or. &
         & (points(ip, 2) .lt. y(1)) .or. (points(ip, 2) .gt. y(ny)) .or. &
         & (points(ip, 3) .lt. z(1)) .or. (points(ip, 3) .gt. z(nz)) &
         & ) then     
        newvals(ip) = fill_value
        CYCLE
    endif

    call hunt(x, nx, points(ip, 1), ix)
    call hunt(y, ny, points(ip, 2), iy)
    call hunt(z, nz, points(ip, 3), iz)

    if ((ix > nx - 1) .or. (iy > ny - 1) .or. (iz > nz - 1) .or. &
        & (ix < 1) .or. (iy < 1) .or. (iz < 1)) then
        newvals(ip) = fill_value
        CYCLE
    endif

    ! this follows bilinear/trilinear interpolation from Wikipedia:

    ! calculate distances
    xd = (points(ip, 1) - x(ix)) / (x(ix + 1) - x(ix))
    yd = (points(ip, 2) - y(iy)) / (y(iy + 1) - y(iy))
    zd = (points(ip, 3) - z(iz)) / (z(iz + 1) - z(iz))

    ! first interpolation
    c00 = vals(ix, iy,   iz)   * (1d0 - xd) + vals(ix+1, iy,   iz)   * xd
    c01 = vals(ix, iy,   iz+1) * (1d0 - xd) + vals(ix+1, iy,   iz+1) * xd
    c10 = vals(ix, iy+1, iz)   * (1d0 - xd) + vals(ix+1, iy+1, iz)   * xd
    c11 = vals(ix, iy+1, iz+1) * (1d0 - xd) + vals(ix+1, iy+1, iz+1) * xd

    c0 = c00 * (1d0 - yd) + c10 * yd
    c1 = c01 * (1d0 - yd) + c11 * yd

    newvals(ip) = c0 * (1d0 - zd) + c1 * zd

end do
!$OMP END DO
!$OMP END PARALLEL


end subroutine interpolate

subroutine test_interp()
implicit none
INTEGER, PARAMETER :: n=2
DOUBLE PRECISION ::  vals(n, n, n), x(n), y(n), z(n)
INTEGER :: ix, iy, iz
DOUBLE PRECISION, DIMENSION(1) :: res
DOUBLE PRECISION, DIMENSION(1, 3) :: points

x = (/0d0, 1d0/)
y = (/0d0, 1d0/)
z = (/0d0, 1d0/)

do  ix = 1, n
    do  iy = 1, n
        do  iz = 1, n
            vals(ix, iy, iz) = iz
        end do
    end do
end do

points(1, :) = (/0.5, 0.5, 0.5/)

call interpolate(x, y, z, vals, points, n, n, n, 1, res)

write(*,*) res

end subroutine test_interp

! =============================================================================

subroutine mark_streamline(mask, x, y, z, r, nx, ny, line, np)
implicit none

integer, intent(in) :: nx, ny, np
double precision, intent(in) :: x(nx), y(ny), z, r, line(np, 3)
logical, intent(out) :: mask(nx, ny)

double precision :: d1_sq, d2(3), el(3), d, length
double precision :: xmin, xmax, ymin, ymax, xx, yy
logical :: point_mask(np)
integer :: ix, iy, ip, i_next

! first we check which parts of the streamline are within one `r`
! of our z-layer, or whether the line is crossing the layer within the next step
point_mask = .false.
do ip = 1, np
    i_next = min(ip + 1, np)
    if ((sign(1d0, line(ip, 3) - z) .ne. sign(1d0, line(i_next, 3) - z)) .or. (ABS(line(ip, 3) - z) .le. r)) then
        point_mask(ip) = .true.
        point_mask(i_next) = .true.
    endif
enddo

! now for each pixel, we need to compute all distances to the lines and to the points
mask = .false.

do ip = 1, np
    ! if the point mask of this point is not set, we ignore it
    if (.not.(point_mask(ip))) cycle

    xmin = min(line(ip,1), line(min(ip+1, np),1))
    xmax = max(line(ip,1), line(min(ip+1, np),1))
    ymin = min(line(ip,2), line(min(ip+1, np),2))
    ymax = max(line(ip,2), line(min(ip+1, np),2))

    do ix = 1, nx
        xx = x(ix)
        ! if we are too far away, skip
        if ((xx < xmin - r) .or. (xx > xmax + r)) cycle
        
        do iy = 1, ny
            yy = y(iy)
            !if point is already colored: we can skip it
            if (mask(ix, iy)) cycle

            ! if we are too far away, skip
            if ((yy < ymin - r) .or. (yy> ymax + r)) cycle

            ! compute distance to point
            d2 = (/xx, yy, z/) - line(ip, :)
            if (NORM2(d2) .le. r) then
                mask(ix, iy) = .true.
                cycle
            endif

            ! next: compute the distance to the next line segment if there is one
            if (ip == np) cycle
            if (.not.point_mask(ip+1)) cycle
            
            ! first the unit vector along the line
            el = line(ip+1,:) - line(ip,:)
            length = norm2(el)
            el = el / length

            ! now the projected distances parallel and perpendicular to the line
            ! check that we are within the length of the line and no less than 
            ! one radius away perpendicular to it
            d = dot_product(d2, el)
            d1_sq = dot_product(d2, d2) - d**2
            if ((d1_sq .le. r**2) .and. (d .ge. 0) .and. (d .le. length)) then
                mask(ix, iy) = .true.
            endif
        enddo
    end do
end do

end subroutine mark_streamline


! Renders the view of an RGB image stack along one axis.
!
! The ray goes front to back. It keeps the transmission T (1 at the front):
! every non-empty voxel adds its color times T * a, and absorbs a fraction
! `a` of the light from further back, so T -> T * (1 - a). The ray stops
! when T < 0.5/255: everything behind cannot change the color anymore.
! This is the same sum as compositing back to front, with constant opacity.
!
! data(3, nx, ny, nz) is the uint8 image stack. Fortran has no unsigned
! integers, so it is passed as int8 (no copy) and converted with iand(.., 255).
! axis = 1, 2, 3: rays along x, y, z.
! backward = 0: the observer sits at index 1 and looks in ascending direction.
! backward = 1: the observer sits at the last index and looks in descending direction.
! n1, n2: size of the image: the two axes other than `axis`, in order.
subroutine render_view(data, axis, backward, n_tauone, empty_colors, bg, n1, n2, image, nx, ny, nz, nempty)
!f2py threadsafe
    implicit none
    integer, intent(in) :: nx, ny, nz, nempty, axis, backward, n1, n2
    integer(kind=1), intent(in) :: data(3, nx, ny, nz)
    integer, intent(in) :: empty_colors(3, nempty)
    double precision, intent(in) :: n_tauone, bg(3)
    double precision, intent(out) :: image(3, n1, n2)
    double precision, parameter :: threshold = 0.5d0 / 255d0
    double precision :: a, T, col(3)
    integer :: j1, j2, k, kk, depth, ie, ix, iy, iz, ic(3)

    a = 1d0 - exp(-1d0 / n_tauone)
    select case (axis)
    case (1); depth = nx
    case (2); depth = ny
    case default; depth = nz
    end select

    !$OMP PARALLEL DO NUM_THREADS(numthreads) COLLAPSE(2) &
    !$OMP PRIVATE(j1, j2, k, kk, ie, ix, iy, iz, ic, col, T)
    do j2 = 1, n2
        do j1 = 1, n1
            col = 0d0
            T = 1d0
            ray: do k = 1, depth
                kk = k
                if (backward /= 0) kk = depth + 1 - k
                select case (axis)
                case (1); ix = kk; iy = j1; iz = j2
                case (2); ix = j1; iy = kk; iz = j2
                case default; ix = j1; iy = j2; iz = kk
                end select

                ic = iand(int(data(:, ix, iy, iz)), 255)

                do ie = 1, nempty
                    if (all(ic == empty_colors(:, ie))) cycle ray
                enddo

                col = col + T * a * ic
                T = T * (1d0 - a)
                if (T < threshold) exit ray
            enddo ray
            image(:, j1, j2) = col + T * bg
        enddo
    enddo
    !$OMP END PARALLEL DO
end subroutine render_view



subroutine get_colors_1D(stack, icol, nr_in, nc, nout, cols)
    implicit none
    integer, intent(in) :: nc, nr_in, nout
    integer, intent(out) :: icol
    integer, intent(in) :: stack(nr_in, nc)
    integer, intent(out) :: cols(nout, nc)

    integer :: old_mask(nr_in), new_mask(nr_in)
    integer :: col(nc)
    integer ir, nr, new_counter, old_counter

    nr = nr_in

    ! initialize mask as all indices to be checked
    do ir = 1, nr
        old_mask(ir) = ir
    enddo


    ! now look up unique colors
    icol = 1
    do while (nr > 0)
        ! pick first color in remaining colors
        col = stack(old_mask(1), :)
        ! store it in list of colors
        cols(icol, :) = col

        ! we loop through all elements in mask:
        ! old_counter is the index within mask
        ! the value in mask is the row in stack
        new_counter = 0
        do old_counter = 1, nr
            ir = old_mask(old_counter)
            ! if the color in stack is not a match, we keep it
            if (.not. (ALL(stack(ir, :) == col))) then
                new_counter = new_counter + 1
                new_mask(new_counter) = ir
            end if
        enddo

        ! iteration update
        old_mask = new_mask
        nr = new_counter
        icol = icol + 1
    enddo
    icol = max(1,icol - 1)

end subroutine get_colors_1D


subroutine point_cloud(xg, yg, zg, xi, yi, zi, sigma, image, weights, n_sigma, nx, ny, nz, np, ncol)
    implicit none
    integer, intent(in) :: nx, ny, nz, np, n_sigma, ncol
    double precision, intent(in) :: xg(nx), yg(ny), zg(nz)
    double precision, intent(out) :: image(nx, ny, nz, ncol)
    !f2py integer :: ncol = 1
    !f2py double precision optional, intent(in) :: weights(np, ncol) = 1.0
    double precision, intent(in) :: xi(np), yi(np), zi(np), sigma(np), weights(np, ncol)

    double precision, parameter :: PI=4.D0 * DATAN(1.D0)
    double precision, parameter :: fact = 1 / (sqrt(2 * PI)) ! denominator of the gaussian

    integer :: ix, iy, iz, istar, ix0, iy0, ix1, iy1, tick

    double precision :: lower_bound(np), upper_bound(np), perc_progress

    character*1 creturn
    creturn = achar(13)  !  generate carriage return

    ! assure number of threads is up to date
    call set_threads()

    lower_bound = zi - n_sigma * sigma
    upper_bound = zi + n_sigma * sigma

    image = 0.0

    ! loop through slices: since each thread fills one slice, we can have the image array be shared (no overwriting)
    !$OMP PARALLEL NUM_THREADS(numthreads)  PRIVATE(ix, iy, iz, istar, ix0, ix1, iy0, iy1) SHARED(image, tick)
    tick = 0
    !$ if (omp_get_thread_num()==0) write(*, '(A, I3)') 'number of threads', omp_get_num_threads()
    !$OMP DO SCHEDULE(STATIC)
    DO iz = 1, nz

        ! find the lowest and highest indices of stars that may contribute
        ! note: this might actually include stars outside of their n_sigma
        ! contribution range
        do istar = 1, np
            if (.not.( (lower_bound(istar) .le. zg(iz)) .and. (upper_bound(istar) .ge. zg(iz)) )) then
                cycle
            endif
        
            ! find the bounds around the star where we might add density
            call cutoff_range(xg, nx, xi(istar), n_sigma * sigma(istar), ix0, ix1)
            call cutoff_range(yg, ny, yi(istar), n_sigma * sigma(istar), iy0, iy1)
                
            DO iy=iy0, iy1
                DO ix=ix0, ix1
                    image(ix, iy, iz, :) = image(ix, iy, iz, :) + weights(istar, :) * &
                        & exp(- ( & 
                            (xg(ix) - xi(istar))**2  + &
                            (yg(iy) - yi(istar))**2  + &
                            (zg(iz) - zi(istar))**2  &
                        ) / (2 * sigma(istar)**2)) * fact / sigma(istar)
                END DO
            END DO
        END DO

        !progress bar
        tick = tick + 1
        perc_progress = (tick-1.0) / (nz - 1.0) * 100
        if (mod(tick, 10) .eq. 0) then
            write(*, "(A, F6.2, A)", ADVANCE='NO') creturn, perc_progress, '% complete'
            call flush(6)
        endif

    END DO
    !$OMP END  DO
    !$OMP END PARALLEL
    write(*, '(A,A)') creturn, '100.00% complete'
    !close(6)
end subroutine point_cloud



subroutine point_cloud_colored_slice(slice, alpha, alpha_mean, xg, yg, z, xi, yi, zi, sigma, weights, &
    &n_sigma, nx, ny, np, nweights, ncol)
    ! computes a slingle slice at height z within the grid xg, yg.
    implicit none
    integer, intent(in) :: nx, ny, np, n_sigma, nweights, ncol

    ! the x, y, and z grid. Image will be computed on x-y-plane.
    double precision, intent(in) :: xg(nx), yg(ny), z

    ! the following sets default values for f2py
    !f2py integer :: ncol = 1
    !f2py double precision optional, intent(in) :: weights(np, nweights) = 1.0

    ! for each of the `np` points, there is x, y, z positions, the size `sigma`
    ! and the `nweights` number of weights to assign colors or alpha
    double precision, intent(in) :: xi(np), yi(np), zi(np), sigma(np)
    double precision, intent(in) :: weights(np, nweights)
    
    ! this will be the output
    integer, intent(out) :: slice(nx, ny, ncol)
    double precision, intent(out) :: alpha(nx, ny)
    double precision, intent(out) :: alpha_mean
    
    ! for normalizing each pixel to a color, we use temp_max
    double precision :: temp_max(nx, ny)
    double precision :: temp_slice(nx, ny, nweights)

    ! some constants
    double precision, parameter :: PI=4.0 * DATAN(1D0)
    double precision, parameter :: fact = 1 / (sqrt(2 * PI)) ! denominator of the gaussian

    ! all the counters and indices
    integer :: ix, iy, istar, ix0, iy0, ix1, iy1, icol
    double precision :: gauss

    ! the mask will be set to either include the last color (if it is like a regular color)
    ! or wheter it will normalize all colors, except the last one (in case its an alpha transparency)
    logical :: mask(nx, ny, nweights)

    ! these show how far down and up a point can influence a slice
    double precision :: lower_bound(np), upper_bound(np)

    if ((ncol.ne.nweights).and.(ncol.ne.nweights-1)) then
        stop 'weights and colors must have same length (=all are colors) or\n&
            &len(weights) == len(colors)+1 (=last weight is treated as alpha)'
    endif

    ! assure number of threads is up to date
    call set_threads()

    lower_bound = zi - n_sigma * sigma
    upper_bound = zi + n_sigma * sigma

    temp_slice = 0.0

    ! we set the mask such that the last entry (alpha) is ignored (unless all should be color-like)
    mask = .true.
    if (nweights .eq. ncol + 1) mask(:, :, nweights) = .false.

    !$OMP PARALLEL NUM_THREADS(numthreads)  PRIVATE(ix, iy, istar, ix0, ix1, iy0, iy1, icol, gauss) &
    !$OMP SHARED(lower_bound, upper_bound, sigma, weights, temp_slice, xg, yg, z, xi, yi, zi)
    !$OMP DO SCHEDULE(STATIC)
    ! find the lowest and highest indices of stars that may contribute
    ! note: this might actually include stars outside of their n_sigma
    ! contribution range
    do istar = 1, np
        if ((lower_bound(istar) .gt. z) .or. (upper_bound(istar) .lt. z)) then
            cycle
        endif
    
        ! find the bounds around the star where we might add density
        call cutoff_range(xg, nx, xi(istar), n_sigma * sigma(istar), ix0, ix1)
        call cutoff_range(yg, ny, yi(istar), n_sigma * sigma(istar), iy0, iy1)
            
        DO iy=iy0, iy1
            DO ix=ix0, ix1
                gauss = exp(- ( &
                        (xg(ix) - xi(istar))**2  + &
                        (yg(iy) - yi(istar))**2  + &
                        (z      - zi(istar))**2  &
                    ) / (2 * sigma(istar)**2)) * fact / sigma(istar)
                ! several stars can overlap the same pixel: update atomically
                ! (OMP ATOMIC only works on scalars, hence the loop)
                DO icol = 1, nweights
                    !$OMP ATOMIC
                    temp_slice(ix, iy, icol) = temp_slice(ix, iy, icol) + weights(istar, icol) * gauss
                END DO
            END DO
        END DO
    END DO
    !$OMP END  DO
    !$OMP END PARALLEL

    ! we normalize all `ncol` entries (i.e. not the last if ncol == nweights-1)
    ! of each cell to a color space, so to [0 ... 255]
    ! the maximum is taken only on the mask, so e.g. only 3 colors while the last
    ! entry is kept a float
    temp_max = MAXVAL(temp_slice, DIM=3, MASK=mask)
    WHERE (temp_max==0) temp_max=1.0
    DO icol = 1, ncol
        slice(:, :, icol) = INT(255 * temp_slice(:, :, icol) / temp_max)
    END DO
    if (ncol .ne. nweights) then
        alpha = temp_slice(:, :, nweights)
        alpha_mean = SUM(alpha) / SIZE(alpha)
    endif

end subroutine point_cloud_colored_slice

! this routines takes a 3D image stack (nx, ny, nz, nc). Here, nc is the number
! of integers that describe a color, so 3 for RGB, 4 for RGBA. This routine determines
! the unique colors within the stack.
!
! This function is just a wrapper to get_colors_batched, due to the limitation of f2py
! of not being able to use allocatable arrays. Therefore we need to compute
! the array sizes and pass all those to `get_colors_batched`.
!
! stack:
!     the 3D image stack of shape (nx, ny, nz, nc) where nc = 3 or 4 for RGB or RGBA
! nx, ny, nz, nc:
!     determine the shape of the image stack
! nout:
!     how many colours could be in the output. This should be less than 8 as we have no more printing channels
! output:
!     the returned colors that were found, up to nout of them
! nresults:
!     how many colors are *actually* returned. the array output would have space for more
subroutine get_colors(stack, nx, ny, nz, nc, nout, nresults, output)
    implicit none
    integer, intent(in) :: nc, nx, ny, nz, nout
    integer, intent(in) :: stack(nx, ny, nz, nc)
    integer, intent(out) :: output(nout, nc), nresults
    
    integer :: batchsize = 10!1000000
    integer :: nr, n_steps, n_all

    nr = nx * ny * nz
    n_steps = max(nr / batchsize, 1)
    n_all = nout * n_steps

    call get_colors_batched(stack, nx, ny, nz, nc, nr, batchsize, n_steps, n_all, nout, output, nresults)

end subroutine get_colors

! this routines takes an image stack (nx, ny, nz, 3 or 4) and determines the unique colors
! due to the limitation of f2py of not being able to use allocatable arrays, we need to use a 
! wrapper that computes the array sizes and passes all those to this function
! this wrapper is `get_colors`.
! stack:
!     the 3D image stack of shape (nx, ny, nz, nc) where nc = 3 or 4 for RGB or RGBA
! nx, ny, nz, nc:
!     determine the shape of the image stack
! nr: 
!     numbers of rows in the flattened stack, that is (nx*ny*nz, nc)
! batchsize:
!     how many colors are in one batch
! n_steps:
!   full stack is broken up into n_steps batches, so this is n_steps = max(nr / batchsize, 1)
! n_all: 
!   how large the results from all batches are. Each result is up to "nout", so
!   n_all = nout * n_steps
! nout:
!     how many colours could be in the output. This should be less than 8 as we have no more printing channels
! output:
!     the returned colors that were found, up to nout of them
! nresults:
!     how many colors are *actually* returned. the array output would have space for more
subroutine get_colors_batched(stack, nx, ny, nz, nc, nr, batchsize, n_steps, n_all, nout, output, nresults)
    implicit none
    integer, intent(in) :: nr, n_steps, nc, nx, ny, nz, nout, n_all, batchsize
    integer, intent(in) :: stack(nx, ny, nz, nc)
    integer, intent(out) :: output(nout, nc), nresults
    integer :: flatstack(nr, nc), results(nout, nc)
    integer :: allresults(n_all, nc)
    
    integer :: ir, ix, iy, iz, i_step, i_start, i_end, icol

    ! flatten data

    do iz = 1, nz
        do iy = 1, ny
            do ix = 1, nx
                ir = (iz - 1) * nx * ny + (iy - 1) * nx + ix
                flatstack(ir, :) = stack(ix, iy, iz, :)
            enddo
        enddo
    enddo
    
    ! now we break it up into batches
    nresults = 0

    ! we get the results for each batch and store them in allresults
    do i_step = 1, n_steps
        
        i_start = (i_step - 1) * batchsize + 1
        i_end = i_step * batchsize
        if (i_step == n_steps) i_end = nr

        call get_colors_1D(flatstack(i_start:i_end, :), icol, i_end - i_start + 1, nc, nout, results)
        
        allresults(nresults+1:nresults+icol, :) = results(1:icol, :)
        nresults = nresults + icol

    enddo

    ! and call the method on the results of the batches
    icol = nresults
    call get_colors_1D(allresults(1:nresults, :), nresults, icol, nc, nout, output)

end subroutine get_colors_batched


end module